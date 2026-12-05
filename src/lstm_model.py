"""
Этап 4. LSTM-модель: прогноз энергии на t+1 по окну из L последних наблюдений.
Окно L = 12 (один час при шаге 5 мин). К выходу LSTM добавляется
план на следующий интервал, как и у моделей этапа 3.
"""
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from config import SEED, TABLES, FIG, MODELS
from features import STEP_FEATURES, PLAN_FEATURES
from ml_models import load_data, metrics

L = 12
HIDDEN = 32
EPOCHS = 100
PATIENCE = 10
LR = 1e-3
BATCH = 128


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class LSTMNet(nn.Module):
    def __init__(self, n_step, n_plan, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_step, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_plan, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, seq, plan):
        out, _ = self.lstm(seq)
        h = out[:, -1, :]
        return self.head(torch.cat([h, plan], dim=1)).squeeze(1)


def make_windows(step_arr, plan_arr, rows):
    """Окно для образца t: строки t-L+1..t. Входы могут захватывать
    конец предыдущей части (это прошлое), цель t+1 всегда своя."""
    seq = np.stack([step_arr[r - L + 1:r + 1] for r in rows])
    return torch.tensor(seq, dtype=torch.float32), torch.tensor(plan_arr[rows], dtype=torch.float32)


def main():
    set_seed(SEED)
    df, f, idx = load_data()
    tr, va, te = idx["train"], idx["val"], idx["test"]

    # масштабирование настраивается только на обучающей части
    sc_step = StandardScaler().fit(f[STEP_FEATURES].values[tr])
    sc_plan = StandardScaler().fit(f[PLAN_FEATURES].values[tr])
    step_arr = sc_step.transform(f[STEP_FEATURES].values)
    plan_arr = sc_plan.transform(f[PLAN_FEATURES].values)
    y = f["y_e"].values
    y_mean, y_std = y[tr].mean(), y[tr].std()

    data = {}
    for name, rows in [("train", tr), ("val", va), ("test", te)]:
        s, p = make_windows(step_arr, plan_arr, rows)
        data[name] = (s, p, torch.tensor((y[rows] - y_mean) / y_std, dtype=torch.float32))

    model = LSTMNet(len(STEP_FEATURES), len(PLAN_FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(SEED)

    hist = []
    best, best_state, wait = np.inf, None, 0
    n_tr = len(tr)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        # перемешиваются готовые окна, порядок внутри окна сохраняется
        perm = torch.randperm(n_tr, generator=g)
        tot = 0.0
        for i in range(0, n_tr, BATCH):
            b = perm[i:i + BATCH]
            s, p, t = data["train"][0][b], data["train"][1][b], data["train"][2][b]
            opt.zero_grad()
            loss = loss_fn(model(s, p), t)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(data["val"][0], data["val"][1]), data["val"][2]).item()
        hist.append((epoch, tot / n_tr, vl))
        if vl < best - 1e-4:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Ранняя остановка на эпохе {epoch}, лучшая val MSE {best:.4f}")
                break
    model.load_state_dict(best_state)
    torch.save(best_state, MODELS / "lstm_energy.pt")

    model.eval()
    preds = pd.read_csv(TABLES / "predictions.csv", parse_dates=["timestamp"])
    out = {}
    with torch.no_grad():
        for name in ["val", "test"]:
            p = model(data[name][0], data[name][1]).numpy() * y_std + y_mean
            out[name] = p
    preds["LSTM"] = np.r_[out["val"], out["test"]]
    preds.to_csv(TABLES / "predictions.csv", index=False, encoding="utf-8-sig")

    res = pd.read_csv(TABLES / "ml_metrics.csv")
    res = res[res["Модель"] != "LSTM"]
    for s in ["val", "test"]:
        m = preds["split"] == s
        res = pd.concat([res, pd.DataFrame([{"Модель": "LSTM", "Выборка": s,
                                             **metrics(preds.loc[m, "y_e"], preds.loc[m, "LSTM"])}])])
    res.to_csv(TABLES / "ml_metrics.csv", index=False, encoding="utf-8-sig")

    h = pd.DataFrame(hist, columns=["epoch", "train_mse", "val_mse"])
    h.to_csv(TABLES / "lstm_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(h.epoch, h.train_mse, label="обучение")
    ax.plot(h.epoch, h.val_mse, label="валидация")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE (масштаб. цель)")
    ax.set_title("Кривые обучения LSTM")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "06_lstm_learning.png", dpi=120)
    plt.close(fig)
    print(res[res["Выборка"] == "test"].round(3).to_string(index=False))
    print(f"Эпох обучено: {len(h)}, torch {torch.__version__}")


if __name__ == "__main__":
    main()

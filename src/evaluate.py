"""
Итоговое сравнение моделей на тестовом периоде и график "факт - прогноз".
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TABLES, FIG

MODELS_ORDER = ["Базовый прогноз", "Линейная регрессия", "Случайный лес",
                "Градиентный бустинг", "LSTM"]


def main():
    res = pd.read_csv(TABLES / "ml_metrics.csv")
    test = res[res["Выборка"] == "test"].drop(columns="Выборка")
    test = test.set_index("Модель").loc[MODELS_ORDER + ["Опорная модель (без истории энергии)"]]
    test = test.round(3)
    test.to_csv(TABLES / "model_comparison_test.csv", encoding="utf-8-sig")
    print(test.to_string())

    preds = pd.read_csv(TABLES / "predictions.csv", parse_dates=["timestamp"])
    t = preds[preds.split == "test"]
    part = t[(t.timestamp >= "2026-11-01 05:00") & (t.timestamp < "2026-11-02 00:00")]

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(part.timestamp, part.y_e, color="k", lw=1.4, label="факт")
    ax[0].plot(part.timestamp, part["Базовый прогноз"], lw=0.9, ls="--", label="базовый прогноз")
    ax[0].plot(part.timestamp, part["Линейная регрессия"], lw=0.9, label="линейная регрессия")
    ax[0].set_ylabel("кВт·ч за 5 мин")
    ax[0].legend(ncol=3)
    ax[0].set_title("Факт и прогноз энергии на следующий интервал, 01.11 (тестовый период)")
    ax[1].plot(part.timestamp, part.y_e, color="k", lw=1.4, label="факт")
    ax[1].plot(part.timestamp, part["Случайный лес"], lw=0.9, label="случайный лес")
    ax[1].plot(part.timestamp, part["LSTM"], lw=0.9, label="LSTM")
    ax[1].set_ylabel("кВт·ч за 5 мин")
    ax[1].legend(ncol=3)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "07_fact_vs_forecast.png", dpi=120)
    plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    lim = (0, t.y_e.max() * 1.05)
    for a, m in zip(axs, MODELS_ORDER[:1] + MODELS_ORDER[2:]):
        a.scatter(t.y_e, t[m], s=3, alpha=0.4)
        a.plot(lim, lim, color="r", lw=0.8)
        a.set_title(f"{m}\nR2 = {test.loc[m, 'R2']:.3f}", fontsize=9)
        a.set_xlabel("факт, кВт·ч")
        a.grid(alpha=0.3)
    axs[0].set_ylabel("прогноз, кВт·ч")
    fig.tight_layout()
    fig.savefig(FIG / "07_scatter.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

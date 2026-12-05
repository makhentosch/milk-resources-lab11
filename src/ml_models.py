"""
Этап 3. Модели машинного обучения для прогноза энергии (и воды)
на следующий интервал: базовый прогноз, линейная регрессия,
случайный лес, градиентный бустинг.
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import DATA_CLEAN, TABLES, MODELS, FIG, SEED
from features import make_features, sample_index, ML_FEATURES, REF_FEATURES


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


FILE_NAMES = {"Линейная регрессия": "linear", "Случайный лес": "rf",
              "Градиентный бустинг": "gb"}


def build_models():
    return {
        "Линейная регрессия": make_pipeline(StandardScaler(), LinearRegression()),
        "Случайный лес": RandomForestRegressor(n_estimators=200, max_depth=14,
                                               min_samples_leaf=3, n_jobs=-1,
                                               random_state=SEED),
        "Градиентный бустинг": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=SEED),
    }


def load_data():
    df = pd.read_csv(DATA_CLEAN, parse_dates=["timestamp"], keep_default_na=False,
                     na_values=[""])
    df["batch_id"] = df["batch_id"].fillna("")
    f = make_features(df)
    idx = sample_index(df, f)
    return df, f, idx


def main():
    df, f, idx = load_data()
    MODELS.mkdir(parents=True, exist_ok=True)
    X = f[ML_FEATURES]
    tr, va, te = idx["train"], idx["val"], idx["test"]
    print(f"Образцов: train {len(tr)}, val {len(va)}, test {len(te)}")

    rows = []
    preds = pd.DataFrame({"row": np.r_[va, te],
                          "split": ["val"] * len(va) + ["test"] * len(te)})
    preds["timestamp"] = df["timestamp"].values[preds["row"] + 1]   # время целевого интервала
    preds["y_e"] = f["y_e"].values[preds["row"]]
    preds["y_w"] = f["y_w"].values[preds["row"]]

    # 1. базовый прогноз: следующий интервал равен текущему
    base = f["e_t"].values
    preds["Базовый прогноз"] = base[preds["row"]]
    for s, ii in [("val", va), ("test", te)]:
        rows.append({"Модель": "Базовый прогноз", "Выборка": s, **metrics(f["y_e"].values[ii], base[ii])})

    for name, model in build_models().items():
        model.fit(X.values[tr], f["y_e"].values[tr])
        p = model.predict(X.values[preds["row"]])
        preds[name] = p
        for s in ["val", "test"]:
            m = preds["split"] == s
            rows.append({"Модель": name, "Выборка": s, **metrics(preds.loc[m, "y_e"], p[m])})
        joblib.dump(model, MODELS / f"energy_{FILE_NAMES[name]}.joblib")
        if name == "Случайный лес":
            imp = pd.Series(model.feature_importances_, index=ML_FEATURES).sort_values()
            fig, ax = plt.subplots(figsize=(6, 5))
            imp.tail(12).plot.barh(ax=ax)
            ax.set_title("Важность признаков (случайный лес)")
            fig.tight_layout()
            fig.savefig(FIG / "05_feature_importance.png", dpi=120)
            plt.close(fig)

    # модель воды на следующий интервал
    wm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                       early_stopping=False, random_state=SEED)
    wm.fit(X.values[tr], f["y_w"].values[tr])
    preds["Вода, бустинг"] = wm.predict(X.values[preds["row"]])
    wrows = []
    for s in ["val", "test"]:
        m = preds["split"] == s
        wrows.append({"Модель": "Базовый прогноз (вода)", "Выборка": s,
                      **metrics(preds.loc[m, "y_w"], f["w_t"].values[preds.loc[m, "row"]])})
        wrows.append({"Модель": "Градиентный бустинг (вода)", "Выборка": s,
                      **metrics(preds.loc[m, "y_w"], preds.loc[m, "Вода, бустинг"])})
    joblib.dump(wm, MODELS / "water_boosting.joblib")

    # опорная модель "нормального" потребления для детектора отклонений
    ref = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                        early_stopping=False, random_state=SEED)
    ref.fit(f[REF_FEATURES].values[tr], f["y_e"].values[tr])
    preds["Опорная модель"] = ref.predict(f[REF_FEATURES].values[preds["row"]])
    for s in ["val", "test"]:
        m = preds["split"] == s
        rows.append({"Модель": "Опорная модель (без истории энергии)", "Выборка": s,
                     **metrics(preds.loc[m, "y_e"], preds.loc[m, "Опорная модель"])})
    joblib.dump(ref, MODELS / "energy_reference.joblib")

    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "ml_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(wrows).to_csv(TABLES / "water_metrics.csv", index=False, encoding="utf-8-sig")
    preds.to_csv(TABLES / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 140)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(wrows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

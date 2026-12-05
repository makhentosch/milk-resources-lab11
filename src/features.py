"""
Признаки для прогноза на следующий интервал.
Строка t содержит только то, что известно к моменту t:
текущие измерения, их историю и сменное задание (план) на t+1.
Будущие измерения и будущий выпуск в признаки не попадают.
"""
import numpy as np
import pandas as pd

from config import STEPS_H

# признаки текущего состояния (используются и в LSTM как шаг последовательности)
STEP_FEATURES = ["milk_flow", "inlet_temperature", "process_temperature", "pressure",
                 "equipment_load", "ambient_temperature", "downtime_min",
                 "mode_production", "mode_washing", "e_t", "w_t",
                 "hour_sin", "hour_cos"]

# плановые признаки на следующий интервал
PLAN_FEATURES = ["plan_next_flow", "plan_next_production", "plan_next_washing",
                 "plan_next_start"]

HISTORY_FEATURES = ["e_lag1", "e_lag2", "e_roll6", "e_roll12", "w_lag1", "w_roll6",
                    "flow_lag1"]

ML_FEATURES = STEP_FEATURES + HISTORY_FEATURES + PLAN_FEATURES

# для детектора отклонений: без истории потребления энергии и воды,
# иначе модель "подстраивается" под отклонение и перестаёт его замечать
REF_FEATURES = [f for f in STEP_FEATURES if f not in ("e_t", "w_t")] + ["flow_lag1"] + PLAN_FEATURES


def make_features(df):
    f = pd.DataFrame(index=df.index)
    for c in ["milk_flow", "inlet_temperature", "process_temperature", "pressure",
              "equipment_load", "ambient_temperature", "downtime_min"]:
        f[c] = df[c].astype(float)
    f["mode_production"] = (df["operating_mode"] == "production").astype(float)
    f["mode_washing"] = (df["operating_mode"] == "washing").astype(float)

    e = df["electricity_kwh"].astype(float)
    w = df["water_l"].astype(float)
    f["e_t"] = e
    f["w_t"] = w
    f["e_lag1"] = e.shift(1)
    f["e_lag2"] = e.shift(2)
    f["e_roll6"] = e.rolling(6).mean()
    f["e_roll12"] = e.rolling(STEPS_H).mean()
    f["w_lag1"] = w.shift(1)
    f["w_roll6"] = w.rolling(6).mean()
    f["flow_lag1"] = df["milk_flow"].shift(1)

    ts = pd.to_datetime(df["timestamp"])
    hour = ts.dt.hour + ts.dt.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # план на t+1 известен заранее из сменного задания
    pm_next = df["plan_mode"].shift(-1)
    f["plan_next_flow"] = df["plan_flow"].shift(-1)
    f["plan_next_production"] = (pm_next == "production").astype(float)
    f["plan_next_washing"] = (pm_next == "washing").astype(float)
    f["plan_next_start"] = ((pm_next == "production") & (df["plan_mode"] != "production")).astype(float)

    # цели: потребление на следующем интервале
    target_e = df["electricity_raw"] if "electricity_raw" in df else df["electricity_kwh"]
    target_w = df["water_raw"] if "water_raw" in df else df["water_l"]
    f["y_e"] = target_e.shift(-1)
    f["y_w"] = target_w.shift(-1)
    return f


def sample_index(df, f, min_hist=STEPS_H):
    """Индексы строк-образцов для train/val/test.
    Цель t+1 должна лежать в той же части, что и t (без пересечения границ)."""
    split = df["split"].values
    nxt = np.roll(split, -1)
    ok = (split == nxt)
    ok[-1] = False
    ok[:min_hist] = False
    ok &= f["y_e"].notna().values & f["y_w"].notna().values
    ok &= f["plan_next_flow"].notna().values
    idx = {}
    for s in ["train", "val", "test"]:
        idx[s] = np.where(ok & (split == s))[0]
    return idx

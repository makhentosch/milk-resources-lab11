"""
Генерация синтетического датасета линии 1 (пастеризованное молоко).
Все результаты работы получены на этих симуляционных данных.
"""
import numpy as np
import pandas as pd

from config import (SEED, N_DAYS, STEPS_DAY, STEPS_H, START_DATE, CIP_STEPS,
                    CIP_MAX_RUN_H, DATA_RAW, ANOMALY_LOG)
from simulator import simulate_line, ambient_profile, inlet_profile


def history_plan(rng):
    """Сменные задания линии 1 за N_DAYS суток."""
    n = N_DAYS * STEPS_DAY
    plan_mode = np.array(["idle"] * n, dtype=object)
    plan_flow = np.zeros(n)
    batch = np.array([""] * n, dtype=object)
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")

    for d in range(N_DAYS):
        day0 = d * STEPS_DAY
        t = day0 + 6 * STEPS_H + rng.integers(-4, 9)   # старт 05:40..06:40
        day_end = day0 + STEPS_DAY - 2
        sunday = dates[d].weekday() == 6
        n_batches = rng.integers(4, 8) if sunday else rng.integers(9, 15)
        last_cip = t
        made = 0
        for b in range(n_batches):
            q = float(rng.choice(np.arange(4000, 6001, 100)))
            vol = float(rng.choice([4000, 5000, 5000, 6000]))
            dur = int(np.ceil(vol / q * STEPS_H))
            # санитарное требование: мойка не реже чем через 8 ч
            if t + dur - last_cip > CIP_MAX_RUN_H * STEPS_H:
                plan_mode[t:t + CIP_STEPS] = "washing"
                t += CIP_STEPS
                last_cip = t
            if t + dur + CIP_STEPS > day_end:
                break
            plan_mode[t:t + dur] = "production"
            plan_flow[t:t + dur] = q
            batch[t:t + dur] = f"{dates[d]:%m%d}-{b + 1:02d}"
            t += dur + int(rng.integers(1, 5))
            made += 1
        if made:
            plan_mode[t:t + CIP_STEPS] = "washing"   # мойка в конце смены
    return plan_mode, plan_flow, batch


def find_production_start(plan_mode, approx_step):
    """Первый интервал производства не раньше approx_step."""
    idx = np.where(plan_mode[approx_step:] == "production")[0]
    return approx_step + int(idx[0])


def make_anomalies(plan_mode):
    """Сценарии отклонений: известные моменты, нужны для оценки детектора."""
    spec = [
        # день, час, длительность ч, тип, величина
        (4, 9, 5, "fouling", 0.30),
        (12, 14, 3, "chiller", 0.25),
        (19, 10, 2, "pump", 0.20),
        (27, 11, 4, "fouling", 0.30),
        (30, 9, 3, "chiller", 0.25),
        (32, 12, 5, "fouling", 0.35),
        (33, 15, 2, "pump", 0.20),
    ]
    out = []
    for day, hour, dur_h, typ, mag in spec:
        s = find_production_start(plan_mode, day * STEPS_DAY + hour * STEPS_H)
        out.append({"start": s, "end": s + dur_h * STEPS_H, "type": typ, "mag": mag})
    return out


def spoil(df, rng):
    """Портим данные как в реальной выгрузке: пропуски, дубли, сбитый порядок."""
    df = df.copy()
    n = len(df)
    for col, share in [("inlet_temperature", 0.006), ("process_temperature", 0.005),
                       ("pressure", 0.006), ("ambient_temperature", 0.004),
                       ("electricity_kwh", 0.002), ("water_l", 0.002)]:
        idx = rng.choice(n, int(n * share), replace=False)
        df.loc[idx, col] = np.nan
    # пропавшие записи (связь с контроллером)
    lost = rng.choice(np.arange(100, n - 100), 4, replace=False)
    df = df.drop(index=lost)
    # повторно выгруженные строки
    dup = df.sample(15, random_state=SEED)
    df = pd.concat([df, dup])
    # несколько строк не по порядку
    df = df.reset_index(drop=True)
    for i in rng.choice(np.arange(10, len(df) - 10), 5, replace=False):
        a, b = df.iloc[i].copy(), df.iloc[i + 1].copy()
        df.iloc[i], df.iloc[i + 1] = b, a
    return df


def main():
    rng = np.random.default_rng(SEED)
    plan_mode, plan_flow, batch = history_plan(rng)
    n = len(plan_mode)
    amb = ambient_profile(n, 0, rng)
    inlet = inlet_profile(n, rng)
    anomalies = make_anomalies(plan_mode)

    sim = simulate_line(plan_mode, plan_flow, amb, inlet, rng,
                        stoppages=True, anomalies=anomalies)

    ts = pd.date_range(START_DATE, periods=n, freq="5min")
    df = pd.DataFrame({"timestamp": ts, "batch_id": batch, "product_type": "pasteurized_milk"})
    for k in ["milk_flow", "inlet_temperature", "process_temperature", "pressure",
              "equipment_load", "ambient_temperature", "operating_mode",
              "electricity_kwh", "water_l", "output_l", "downtime_min"]:
        df[k] = sim[k]
    df["plan_mode"] = plan_mode
    df["plan_flow"] = plan_flow
    # партия указывается только при фактическом производстве
    df.loc[df["operating_mode"] != "production", "batch_id"] = ""
    df["anomaly"] = sim["anomaly"]

    num = ["milk_flow", "inlet_temperature", "process_temperature", "pressure",
           "equipment_load", "ambient_temperature", "electricity_kwh", "water_l",
           "output_l"]
    df[num] = df[num].round(3)

    raw = spoil(df, rng)
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(DATA_RAW, index=False)

    log = pd.DataFrame(anomalies)
    log["start_time"] = ts[log["start"]]
    log["end_time"] = ts[log["end"] - 1]
    log[["start_time", "end_time", "type", "mag"]].to_csv(ANOMALY_LOG, index=False)
    print(f"Сохранено {len(raw)} строк в {DATA_RAW.name}, событий отклонений: {len(log)}")


if __name__ == "__main__":
    main()

"""
Передача прогнозов и рекомендаций в виртуальный цех через JSON.
Файл vr/data/state.json читается страницей vr/index.html
(или отдаётся через REST: GET /api/state, см. vr/serve.py).
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from config import DATA_CLEAN, TABLES, VR_DATA, STEPS_DAY, STEPS_H, electricity_price
from anomaly import MESSAGE

# расчётные доли потребления по участкам (по паспортным мощностям)
ENERGY_SHARE = {"tank": 0.08, "pasteurizer": 0.42, "cooler": 0.35, "filler": 0.15}
WATER_SHARE = {"tank": 0.10, "pasteurizer": 0.45, "cooler": 0.25, "filler": 0.20}

MON_START = "2026-10-31 00:00"     # сутки тестового периода с заложенным событием


def r(a, k=2):
    return [None if pd.isna(x) else round(float(x), k) for x in a]


def monitor_block():
    df = pd.read_csv(DATA_CLEAN, parse_dates=["timestamp"])
    preds = pd.read_csv(TABLES / "predictions.csv", parse_dates=["timestamp"])
    an = pd.read_csv(TABLES / "anomaly_test.csv", parse_dates=["timestamp"])
    t0 = pd.Timestamp(MON_START)
    part = df[(df.timestamp >= t0) & (df.timestamp < t0 + pd.Timedelta("1D"))].reset_index(drop=True)

    # прогноз на следующий интервал, сделанный в момент t (цель t + 5 мин)
    p = preds.set_index("timestamp")
    nxt = part.timestamp + pd.Timedelta("5min")
    e_next = p["LSTM"].reindex(nxt).values
    w_next = p["Вода, бустинг"].reindex(nxt).values
    # прогноз, который был сделан для текущего интервала (для сравнения с фактом)
    e_now = p["LSTM"].reindex(part.timestamp).values
    a = an.set_index("timestamp")
    alert = a["alert"].reindex(part.timestamp).fillna(False).astype(bool).values
    resid = a["resid"].reindex(part.timestamp).values

    # уровень в резервуаре сырья: приёмка молока в 05:30 и 13:30
    level = []
    lv = 25000.0
    for i, row in part.iterrows():
        hm = row.timestamp.hour * 60 + row.timestamp.minute
        if hm in (5 * 60 + 30, 13 * 60 + 30):
            lv += 35000
        lv -= row.milk_flow / STEPS_H
        lv = min(max(lv, 0), 100000)
        level.append(lv)

    thr = float(np.percentile(np.abs(preds[preds.split == "val"].y_e -
                                     preds[preds.split == "val"]["Опорная модель"]), 95))
    return {
        "line": 1,
        "date": t0.strftime("%d.%m.%Y"),
        "time": [t.strftime("%H:%M") for t in part.timestamp],
        "mode": part.operating_mode.tolist(),
        "batch": part.batch_id.fillna("").tolist(),
        "flow": r(part.milk_flow, 0),
        "inlet": r(part.inlet_temperature, 1),
        "temp": r(part.process_temperature, 1),
        "pressure": r(part.pressure, 2),
        "load": r(part.equipment_load, 1),
        "ambient": r(part.ambient_temperature, 1),
        "e": r(part.electricity_kwh, 3),
        "w": r(part.water_l, 1),
        "out": r(part.output_l, 1),
        "downtime": r(part.downtime_min, 0),
        "e_next": r(e_next, 3),
        "w_next": r(w_next, 1),
        "e_now_pred": r(e_now, 3),
        "resid": r(resid, 3),
        "alert": [bool(x) for x in alert],
        "tank_level": r(level, 0),
        "threshold": round(thr, 3),
        "message": MESSAGE,
    }


def main():
    with open(TABLES / "schedules.json", encoding="utf-8") as fh:
        schedules = json.load(fh)
    state = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Результаты получены на симуляционных данных",
        "product": "Пастеризованное молоко 2,5%",
        "step_min": 5,
        "energy_share": ENERGY_SHARE,
        "water_share": WATER_SHARE,
        "price_e": [electricity_price((t // STEPS_H) % 24) for t in range(STEPS_DAY)],
        "price_w": 0.4,
        "monitor": monitor_block(),
        "schedules": schedules,
    }
    VR_DATA.mkdir(parents=True, exist_ok=True)
    with open(VR_DATA / "state.json", "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False)
    print(f"state.json записан, предупреждений в окне мониторинга: {sum(state['monitor']['alert'])}")


if __name__ == "__main__":
    main()

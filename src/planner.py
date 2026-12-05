"""
Этап 6. Формирование рекомендаций по распределению производственной нагрузки.

Перебираются допустимые варианты выполнения суточного плана:
 - работа одной линии;
 - распределение партий между двумя линиями;
 - изменение времени запуска;
 - изменение производительности в пределах 4000..6000 л/ч
   (этот диапазон представлен в обучающих данных).

Для каждого варианта:
 1) строится расписание с обязательными мойками CIP;
 2) расписание прогоняется через симулятор линии (одинаковый seed для всех вариантов);
 3) модель машинного обучения даёт прогноз энергии и воды на каждый следующий интервал;
 4) считается стоимость J(u) = sum_t c_e(t) * E_t(u) + c_w * W(u) и проверяются ограничения.
"""
import math
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from config import (SEED, STEPS_H, STEPS_DAY, CIP_STEPS, CHANGEOVER_STEPS, CIP_MAX_RUN_H,
                    BATCH_VOLUME, LOSS, FLOW_MIN, FLOW_MAX, PAST_TEMP_LOW, PAST_TEMP_HIGH,
                    WATER_PRICE, electricity_price, MODELS)
from simulator import simulate_line, ambient_profile, inlet_profile
from features import make_features, ML_FEATURES

FLOWS = [4000, 4500, 5000, 5500, 6000]
STARTS_H = [6, 7, 8, 9, 10]
PRICE = np.array([electricity_price((t // STEPS_H) % 24) for t in range(STEPS_DAY)])
PLAN_DATE = "2026-11-05"      # условные сутки планирования (день после тестового периода)


@dataclass
class Scenario:
    name: str
    plan_l: float = 60000             # плановый выпуск, л
    milk_l: float = 70000             # доступное сырьё, л
    # окна доступности линий: список (начало, конец) в часах
    windows: dict = field(default_factory=lambda: {1: [(6, 24)], 2: [(6, 24)]})


def batches_for(plan_l, milk_l):
    """Список объёмов партий сырья. Если сырья не хватает, план сокращается
    до допустимого объёма."""
    need_milk = plan_l / (1 - LOSS) * 1.002     # запас 0,2% на погрешность учёта
    feasible_milk = min(need_milk, milk_l)
    n = math.ceil(feasible_milk / BATCH_VOLUME - 1e-9)
    vols = [feasible_milk / n] * n          # партии одинакового объёма
    return vols, min(plan_l, feasible_milk * (1 - LOSS))


def build_line(vols, flow, start_h, windows):
    """Расписание одной линии на сутки. Возвращает (mode, flow, ok)."""
    mode = np.array(["idle"] * STEPS_DAY, dtype=object)
    fl = np.zeros(STEPS_DAY)
    if not vols:
        return mode, fl, True
    wins = [(int(a * STEPS_H), int(b * STEPS_H)) for a, b in windows]
    wi = 0
    while wi < len(wins) and wins[wi][1] <= start_h * STEPS_H:
        wi += 1
    if wi == len(wins):
        return mode, fl, False
    t = max(int(start_h * STEPS_H), wins[wi][0])
    last_cip = t                 # линия начинает смену после мойки
    dirty = False
    for v in vols:
        dur = math.ceil(v / flow * STEPS_H)
        while True:
            w_end = wins[wi][1]
            if t + dur + CIP_STEPS <= w_end:
                break
            # партия не помещается в окно: моем линию и ждём следующего окна
            if dirty:
                if t + CIP_STEPS > w_end:
                    return mode, fl, False
                mode[t:t + CIP_STEPS] = "washing"
                dirty = False
            wi += 1
            if wi == len(wins):
                return mode, fl, False
            t = wins[wi][0]
            last_cip = t
        if t + dur - last_cip > CIP_MAX_RUN_H * STEPS_H:
            mode[t:t + CIP_STEPS] = "washing"
            t += CIP_STEPS
            last_cip = t
            if t + dur + CIP_STEPS > wins[wi][1]:
                return mode, fl, False
        mode[t:t + dur] = "production"
        fl[t:t + dur] = flow
        # последний интервал партии неполный: дорабатываем остаток объёма
        fl[t + dur - 1] = round(v * STEPS_H - flow * (dur - 1))
        dirty = True
        t += dur + CHANGEOVER_STEPS
    t -= CHANGEOVER_STEPS
    mode[t:t + CIP_STEPS] = "washing"      # обязательная мойка в конце
    return mode, fl, True


class Evaluator:
    """Симуляция + прогноз модели для расписания одной линии (с кэшем)."""

    def __init__(self):
        self.e_model = joblib.load(MODELS / "energy_gb.joblib")
        self.w_model = joblib.load(MODELS / "water_boosting.joblib")
        rng = np.random.default_rng(SEED + 100)
        # одинаковые внешние условия для всех вариантов сценария
        self.amb = ambient_profile(STEPS_DAY, 35, rng)
        self.inlet = inlet_profile(STEPS_DAY, rng)
        self.ts = pd.date_range(PLAN_DATE, periods=STEPS_DAY, freq="5min")
        self.cache = {}

    def line(self, line_id, mode, fl):
        key = (line_id, tuple(mode), tuple(fl))
        if key in self.cache:
            return self.cache[key]
        # одинаковый seed: линии однотипные, сравнение при равных условиях
        rng = np.random.default_rng(SEED)
        if not (mode == "production").any():
            res = self.line_off(mode, fl)
            self.cache[key] = res
            return res
        sim = simulate_line(mode, fl, self.amb, self.inlet, rng, stoppages=False)
        df = pd.DataFrame(sim)
        df["timestamp"] = self.ts
        df["plan_mode"] = mode
        df["plan_flow"] = fl
        f = make_features(df)
        X = f[ML_FEATURES].bfill().fillna(0).values
        e_pred = np.r_[sim["electricity_kwh"][0], self.e_model.predict(X[:-1])]
        w_pred = np.r_[sim["water_l"][0], self.w_model.predict(X[:-1])]
        prod = mode == "production"
        temp_ok = bool(np.all((sim["process_temperature"][prod] >= PAST_TEMP_LOW) &
                              (sim["process_temperature"][prod] <= PAST_TEMP_HIGH)))
        res = {
            "mode": mode, "flow": fl, "sim": sim,
            "E_pred": e_pred, "W_pred": w_pred,
            "E_sim": sim["electricity_kwh"], "W_sim": sim["water_l"],
            "Q": sim["output_l"].sum(),
            "Q_plan": fl.sum() / STEPS_H * (1 - LOSS),
            "milk": fl.sum() / STEPS_H,
            "prod_h": prod.sum() / STEPS_H,
            "temp_ok": temp_ok,
        }
        self.cache[key] = res
        return res


    def line_off(self, mode, fl):
        """Линия в этот день не нужна и отключена: потребления нет."""
        z = np.zeros(STEPS_DAY)
        sim = {"operating_mode": np.array(["idle"] * STEPS_DAY, dtype=object),
               "milk_flow": z, "equipment_load": z, "process_temperature": z + 20,
               "pressure": z, "electricity_kwh": z, "water_l": z, "output_l": z}
        return {"mode": mode, "flow": fl, "sim": sim, "E_pred": z, "W_pred": z,
                "E_sim": z, "W_sim": z, "Q": 0.0, "Q_plan": 0.0, "milk": 0.0,
                "prod_h": 0.0, "temp_ok": True, "off": True}


def summarize(lines, sc, q_target):
    """Показатели варианта по сумме линий."""
    E_p = sum(l["E_pred"] for l in lines)
    W_p = sum(l["W_pred"] for l in lines)
    E_s = sum(l["E_sim"] for l in lines)
    W_s = sum(l["W_sim"] for l in lines)
    Q = sum(l["Q"] for l in lines)
    milk = sum(l["milk"] for l in lines)
    J_p = float((PRICE * E_p).sum() + WATER_PRICE * W_p.sum())
    J_s = float((PRICE * E_s).sum() + WATER_PRICE * W_s.sum())
    Q_plan = sum(l["Q_plan"] for l in lines)
    # выпуск по плану не меньше задания, сырья не больше запаса, температура по техкарте
    ok = (Q_plan >= q_target - 1) and (milk <= sc.milk_l + 1) and all(l["temp_ok"] for l in lines)
    return {"Q": Q, "milk": milk, "E_pred": E_p.sum(), "W_pred": W_p.sum(),
            "E_sim": E_s.sum(), "W_sim": W_s.sum(), "J_pred": J_p, "J_sim": J_s,
            "E_per_l": E_s.sum() / Q if Q else np.nan,
            "W_per_l": W_s.sum() / Q if Q else np.nan, "ok": ok}


def original_variant(sc, ev, vols, flow=5500, start_h=7):
    """Исходный режим (как работает цех сейчас): всё на линии 1, 5500 л/ч, старт 07:00.
    Окна доступности при этом не учитываются: так видно, что план нарушается."""
    m1, f1, ok1 = build_line(vols, flow, start_h, [(start_h, 24)])
    l1 = ev.line(1, m1, f1)
    l2 = ev.line(2, *build_line([], flow, 6, [(6, 24)])[:2])
    # если исходное расписание задевает недоступное окно линии 1, это нарушение
    avail = np.zeros(STEPS_DAY, dtype=bool)
    for a, b in sc.windows[1]:
        avail[int(a * STEPS_H):int(b * STEPS_H)] = True
    conflict = bool(np.any((m1 != "idle") & ~avail))
    return {"desc": f"линия 1, {flow} л/ч, старт {start_h:02d}:00",
            "lines": [l1, l2], "build_ok": ok1 and not conflict}


def search(sc, ev):
    """Перебор допустимых вариантов, выбор минимума J по прогнозу модели."""
    vols, q_target = batches_for(sc.plan_l, sc.milk_l)
    n = len(vols)
    empty = build_line([], 5000, 6, [(6, 24)])
    variants = []
    # одна линия
    for line_id in [1, 2]:
        for q in FLOWS:
            for st in STARTS_H:
                m, f, ok = build_line(vols, q, st, sc.windows[line_id])
                if not ok:
                    continue
                busy = ev.line(line_id, m, f)
                other = ev.line(3 - line_id, *empty[:2])
                lines = [busy, other] if line_id == 1 else [other, busy]
                variants.append({"desc": f"линия {line_id}, {q} л/ч, старт {st:02d}:00",
                                 "type": "одна линия", "lines": lines})
    # две линии: k партий на линию 1, остальные на линию 2
    for k in range(1, n):
        for q in FLOWS:
            for s1 in STARTS_H:
                m1, f1, ok1 = build_line(vols[:k], q, s1, sc.windows[1])
                if not ok1:
                    continue
                l1 = ev.line(1, m1, f1)
                for s2 in STARTS_H:
                    m2, f2, ok2 = build_line(vols[k:], q, s2, sc.windows[2])
                    if not ok2:
                        continue
                    variants.append({
                        "desc": f"линии 1+2 ({k}/{n - k} партий), {q} л/ч, старт {s1:02d}:00/{s2:02d}:00",
                        "type": "две линии", "lines": [l1, ev.line(2, m2, f2)]})
    rows = []
    for v in variants:
        s = summarize(v["lines"], sc, q_target)
        v.update(s)
        rows.append({"вариант": v["desc"], "тип": v["type"], **s})
    table = pd.DataFrame(rows)
    feas = [v for v in variants if v["ok"]]
    best = min(feas, key=lambda v: v["J_pred"]) if feas else None
    return best, table, q_target, vols


def kpi_rows(v, q_target, label):
    if v is None:
        return {"режим": label, "описание": "допустимого варианта нет"}
    l = v["lines"]
    util = [x["prod_h"] for x in l]
    return {
        "режим": label, "описание": v["desc"],
        "Выпуск продукции, л": round(v["Q"]),
        "Потребление энергии, кВт·ч (прогноз)": round(v["E_pred"], 1),
        "Потребление энергии, кВт·ч (симулятор)": round(v["E_sim"], 1),
        "Потребление воды, л (прогноз)": round(v["W_pred"]),
        "Потребление воды, л (симулятор)": round(v["W_sim"]),
        "Энергия на литр, кВт·ч/л": round(v["E_per_l"], 5),
        "Вода на литр, л/л": round(v["W_per_l"], 3),
        "Затраты, тг (прогноз)": round(v["J_pred"]),
        "Затраты, тг (симулятор)": round(v["J_sim"]),
        "Производство линии 1/2, ч": f"{util[0]:.1f} / {util[1]:.1f}",
        "Выполнение ограничений": "да" if v["ok"] else "нет",
    }

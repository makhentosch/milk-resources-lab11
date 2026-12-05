"""
Симулятор пастеризационно-охладительной линии.

Используется в двух местах:
 1) для генерации исторического датасета (generate_data.py);
 2) для проверки вариантов расписания (planner.py).

Зависимости между переменными описаны в REPORT.md, раздел 2.
"""
import numpy as np

from config import (STEPS_H, STEP_MIN, FLOW_NOMINAL, LOSS, PAST_TEMP,
                    P_FIX, P_A, P_B, K_AMB, K_IN, P_START, P_IDLE, P_CIP)

DT_H = STEP_MIN / 60.0


def ambient_profile(n_steps, day0=0, rng=None, noise=True):
    """Температура воздуха в цехе: суточный ход + медленный тренд + шум."""
    t = np.arange(n_steps)
    hour = (t % (24 * STEPS_H)) / STEPS_H
    day = day0 + t // (24 * STEPS_H)
    amb = 22.0 - 0.08 * day + 3.0 * np.sin(2 * np.pi * (hour - 9) / 24)
    if rng is not None and noise:
        # у каждого дня своё смещение (погода)
        n_days = int(day.max() - day0) + 1
        offs = rng.normal(0, 0.8, n_days)
        amb = amb + offs[day - day0] + rng.normal(0, 0.3, n_steps)
    return amb


def inlet_profile(n_steps, rng=None):
    """Температура сырья на выходе из резервуара: молоко немного нагревается за день."""
    t = np.arange(n_steps)
    hour = (t % (24 * STEPS_H)) / STEPS_H
    inlet = 3.8 + 0.06 * np.clip(hour - 6, 0, 18)
    if rng is not None:
        inlet = inlet + rng.normal(0, 0.15, n_steps)
    return inlet


def anomaly_factor(n_steps, anomalies):
    """Множители для энергии и давления по списку событий.
    anomalies: список словарей {start, end, type, mag}"""
    k_e = np.ones(n_steps)
    d_p = np.zeros(n_steps)
    label = np.zeros(n_steps, dtype=int)
    for a in anomalies or []:
        s, e, m = a["start"], a["end"], a["mag"]
        idx = np.arange(s, e)
        if a["type"] == "fouling":
            # загрязнение пластин: рост постепенный
            frac = (idx - s + 1) / (e - s)
            k_e[idx] *= 1 + m * frac
            d_p[idx] += 0.5 * frac
        elif a["type"] == "pump":
            k_e[idx] *= 1 + m
            d_p[idx] += 0.6
        else:  # chiller, extra и прочее: скачок потребления
            k_e[idx] *= 1 + m
        label[idx] = 1
    return k_e, d_p, label


def simulate_line(plan_mode, plan_flow, ambient, inlet, rng,
                  stoppages=True, anomalies=None):
    """Пошаговая симуляция линии по плану.

    plan_mode: массив строк production / idle / washing на каждый интервал
    plan_flow: плановая производительность, л/ч (0 вне производства)
    Возвращает словарь массивов с измерениями.
    """
    n = len(plan_mode)
    k_e, d_p, label = anomaly_factor(n, anomalies)

    mode = np.empty(n, dtype=object)
    flow = np.zeros(n)
    temp = np.zeros(n)
    press = np.zeros(n)
    load = np.zeros(n)
    elec = np.zeros(n)
    water = np.zeros(n)
    output = np.zeros(n)
    downtime = np.zeros(n)

    # шумы генерируем заранее, чтобы при одинаковом seed варианты
    # расписания сравнивались при одинаковых случайных условиях
    z = rng.normal(size=(8, n))
    u = rng.random(size=(3, n))

    long_stop = 0
    prev_mode = "idle"
    T = 60.0
    for t in range(n):
        m = plan_mode[t]
        q = plan_flow[t]
        d = 0.0
        if m == "production" and stoppages:
            if long_stop == 0 and u[0, t] < 0.003:
                long_stop = 3 + int(u[1, t] * 6)      # остановка на 15..40 мин
            if long_stop > 0:
                long_stop -= 1
                m = "idle"
                d = 5.0
            elif u[2, t] < 0.03:
                d = float(1 + int(u[1, t] * 4))      # короткий простой 1..4 мин
        mode[t] = m
        downtime[t] = d

        if m == "production":
            work = (5.0 - d) / 5.0
            q_eff = q * work
            p_run = (P_FIX + P_A * q + P_B * q * q
                     + K_AMB * max(ambient[t] - 15, 0) * q / 1000
                     + K_IN * (inlet[t] - 4) * q / 1000)
            p = p_run * work + P_IDLE * (1 - work)
            if prev_mode != "production":
                p += P_START
            p = p * k_e[t] + 1.5 * z[0, t]
            elec[t] = p * DT_H
            w = 0.07 * q_eff * DT_H + 2 * z[1, t]
            if prev_mode != "production":
                w += 120          # вытеснение воды продуктом
            water[t] = w
            output[t] = q_eff * DT_H * (1 - LOSS) + 3 * z[2, t]
            flow[t] = q_eff + 30 * z[3, t]
            load[t] = q_eff / FLOW_NOMINAL * 100 + 0.8 * z[4, t]
            T_target = PAST_TEMP
            press[t] = 1.0 + 0.00032 * q_eff + d_p[t] + 0.05 * z[5, t]
        elif m == "washing":
            p = P_CIP + (5 if prev_mode != "washing" else 0) + 1.5 * z[0, t]
            elec[t] = p * DT_H
            water[t] = 850 + 30 * z[1, t]
            load[t] = 35 + 2 * z[4, t]
            T_target = 72.0
            press[t] = 2.2 + 0.08 * z[5, t]
        else:
            p = P_IDLE + 0.15 * (ambient[t] - 20) + 0.4 * z[0, t]
            elec[t] = p * DT_H
            water[t] = 3 + abs(z[1, t])
            T_target = 60.0
            press[t] = 0.3 + 0.03 * z[5, t]

        # температура на участке пастеризации стремится к уставке режима
        # перед подачей молока установка выходит на режим на воде,
        # поэтому в производстве температура сразу около уставки
        T = T + 0.6 * (T_target - T) + 0.2 * z[6, t]
        if m == "production":
            T = PAST_TEMP + 0.3 * z[6, t]
            if prev_mode != "production":
                T -= 0.6
        temp[t] = T
        prev_mode = m

    return {
        "operating_mode": mode,
        "milk_flow": np.clip(flow, 0, None),
        "inlet_temperature": inlet,
        "process_temperature": temp,
        "pressure": np.clip(press, 0, None),
        "equipment_load": np.clip(load, 0, 100),
        "ambient_temperature": ambient,
        "electricity_kwh": np.clip(elec, 0, None),
        "water_l": np.clip(water, 0, None),
        "output_l": np.clip(output, 0, None),
        "downtime_min": downtime,
        "anomaly": label,
    }

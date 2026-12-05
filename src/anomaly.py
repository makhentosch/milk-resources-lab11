"""
Этап 5. Обнаружение отклонений потребления энергии по ошибке прогноза
r_t = |E_t - E^_t|. Порог: 95-й процентиль ошибок на валидации.
Предупреждение выдаётся, если порог превышен K интервалов подряд.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TABLES, FIG, ANOMALY_LOG, DATA_CLEAN

K = 3
Q = 95
MESSAGE = ("Обнаружено отклонение потребления энергии. "
           "Требуется проверка режима работы оборудования")


def alerts_from_residuals(res, thr, k=K):
    """Флаг предупреждения на каждом интервале (с k-го превышения подряд)."""
    over = res > thr
    run = np.zeros(len(res), dtype=int)
    c = 0
    for i, o in enumerate(over):
        c = c + 1 if o else 0
        run[i] = c
    return run >= k


def episodes(flags, times):
    """Непрерывные участки предупреждений: список (начало, конец)."""
    out = []
    start = None
    for i, fl in enumerate(flags):
        if fl and start is None:
            start = i
        if not fl and start is not None:
            out.append((times[start], times[i - 1]))
            start = None
    if start is not None:
        out.append((times[start], times[len(flags) - 1]))
    return out


def evaluate(times, flags, events):
    """precision / recall по событиям и задержка обнаружения."""
    eps = episodes(flags, times)
    tp_eps = 0
    for s, e in eps:
        if any((s <= ev.end_time + pd.Timedelta("30min")) and (e >= ev.start_time)
               for ev in events.itertuples()):
            tp_eps += 1
    detected, delays = 0, []
    for ev in events.itertuples():
        m = (times >= ev.start_time) & (times <= ev.end_time) & flags
        if m.any():
            detected += 1
            delays.append((times[m][0] - ev.start_time).total_seconds() / 60)
    return {
        "событий": len(events),
        "обнаружено": detected,
        "эпизодов предупреждений": len(eps),
        "ложных эпизодов": len(eps) - tp_eps,
        "precision": tp_eps / len(eps) if eps else np.nan,
        "recall": detected / len(events) if len(events) else np.nan,
        "средняя задержка, мин": np.mean(delays) if delays else np.nan,
    }


def run_detector(preds, model, events_test, k=K, q=Q):
    val = preds[preds.split == "val"]
    test = preds[preds.split == "test"].copy()
    thr = np.percentile(np.abs(val.y_e - val[model]), q)
    test["resid"] = np.abs(test.y_e - test[model])
    test["alert"] = alerts_from_residuals(test["resid"].values, thr, k)
    stats = evaluate(test.timestamp.values.astype("datetime64[ns]"), test["alert"].values, events_test)
    return thr, test, stats


def main():
    preds = pd.read_csv(TABLES / "predictions.csv", parse_dates=["timestamp"])
    events = pd.read_csv(ANOMALY_LOG, parse_dates=["start_time", "end_time"])
    t0 = preds.loc[preds.split == "test", "timestamp"].min()
    ev_test = events[events.start_time >= t0].reset_index(drop=True)
    ev_test["start_time"] = ev_test["start_time"].values.astype("datetime64[ns]")
    ev_test["end_time"] = ev_test["end_time"].values.astype("datetime64[ns]")

    rows = []
    for model in ["Опорная модель", "Градиентный бустинг", "LSTM"]:
        for k in [1, 3, 6]:
            thr, test, st = run_detector(preds, model, ev_test, k=k)
            rows.append({"Модель": model, "K подряд": k, "Порог, кВт·ч": thr, **st})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "anomaly_metrics.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 160)
    print(tab.round(3).to_string(index=False))

    # основной вариант для системы: опорная модель, K = 3
    thr, test, st = run_detector(preds, "Опорная модель", ev_test)
    test[["timestamp", "y_e", "Опорная модель", "resid", "alert"]].to_csv(
        TABLES / "anomaly_test.csv", index=False, encoding="utf-8-sig")
    log = [{"начало": s, "конец": e, "сообщение": MESSAGE}
           for s, e in episodes(test.alert.values, test.timestamp.values)]
    pd.DataFrame(log).to_csv(TABLES / "alerts_log.csv", index=False, encoding="utf-8-sig")
    print(f"Порог {thr:.3f} кВт·ч, предупреждений: {len(log)}")

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(test.timestamp, test.y_e, lw=0.7, label="факт")
    ax[0].plot(test.timestamp, test["Опорная модель"], lw=0.7, label="прогноз опорной модели")
    ax[0].set_ylabel("кВт·ч за 5 мин")
    ax[0].legend(loc="upper left")
    ax[1].plot(test.timestamp, test.resid, lw=0.7, color="gray", label="ошибка |E - E^|")
    ax[1].axhline(thr, color="red", ls="--", label=f"порог (P{Q} на валидации) = {thr:.2f}")
    al = test[test.alert]
    ax[1].scatter(al.timestamp, al.resid, s=8, color="red", label=f"предупреждение (K={K})", zorder=3)
    for a in ax:
        for ev in ev_test.itertuples():
            a.axvspan(ev.start_time, ev.end_time, color="orange", alpha=0.25)
        a.grid(alpha=0.3)
    ax[1].legend(loc="upper left")
    ax[0].set_title("Тестовый период: обнаружение отклонений (оранжевым: заложенные события)")
    fig.tight_layout()
    fig.savefig(FIG / "08_anomaly_test.png", dpi=120)
    plt.close(fig)
    return thr


def extra_consumption_scenario(thr):
    """Сценарий 'Избыточное потребление': искусственно +20% энергии
    в производстве 01.11 с 10:00 до 13:00 и проверка детектора."""
    preds = pd.read_csv(TABLES / "predictions.csv", parse_dates=["timestamp"])
    df = pd.read_csv(DATA_CLEAN, parse_dates=["timestamp"], usecols=["timestamp", "operating_mode"])
    test = preds[preds.split == "test"].merge(df, on="timestamp", how="left")
    s, e = pd.Timestamp("2026-11-01 10:00"), pd.Timestamp("2026-11-01 12:55")
    m = (test.timestamp >= s) & (test.timestamp <= e) & (test.operating_mode == "production")
    out = []
    for add in [0.10, 0.20, 0.30]:
        y = test.y_e.copy()
        y[m] *= 1 + add
        resid = np.abs(y - test["Опорная модель"]).values
        flags = alerts_from_residuals(resid, thr)
        win = ((test.timestamp >= s) & (test.timestamp <= e)).values
        hit = np.where(flags & win)[0]
        delay = (test.timestamp.iloc[hit[0]] - s).total_seconds() / 60 if len(hit) else np.nan
        out.append({"Добавка энергии": f"+{int(add * 100)}%",
                    "Обнаружено": "да" if len(hit) else "нет",
                    "Задержка, мин": delay,
                    "Интервалов с предупреждением": int((flags & win).sum()),
                    "Интервалов в окне": int(win.sum())})
    tab = pd.DataFrame(out)
    tab.to_csv(TABLES / "scenario_extra_consumption.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    t = main()
    extra_consumption_scenario(t)

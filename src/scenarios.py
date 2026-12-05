"""
Экспериментальные сценарии и сравнение исходного и рекомендуемого режимов.
Сценарий "Избыточное потребление" считается в anomaly.py.
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import TABLES, FIG, STEPS_H, STEPS_DAY, MODE_RU
from planner import (Scenario, Evaluator, search, original_variant, summarize,
                     batches_for, kpi_rows, build_line, PRICE)

SCENARIOS = {
    "base": Scenario("Базовый", plan_l=60000, milk_l=70000),
    "demand": Scenario("Повышенный спрос", plan_l=100000, milk_l=110000),
    "milk": Scenario("Ограничение сырья", plan_l=60000, milk_l=45000),
    "downtime": Scenario("Простой линии", plan_l=60000, milk_l=70000,
                         windows={1: [(6, 9), (13, 24)], 2: [(6, 24)]}),
}


def line_json(l):
    sim = l["sim"]
    return {
        "mode": list(sim["operating_mode"]),
        "plan_mode": list(l["mode"]),
        "flow": np.round(sim["milk_flow"], 0).tolist(),
        "load": np.round(sim["equipment_load"], 1).tolist(),
        "temp": np.round(sim["process_temperature"], 1).tolist(),
        "pressure": np.round(sim["pressure"], 2).tolist(),
        "e": np.round(l["E_sim"], 3).tolist(),
        "e_pred": np.round(l["E_pred"], 3).tolist(),
        "w": np.round(l["W_sim"], 1).tolist(),
        "w_pred": np.round(l["W_pred"], 1).tolist(),
        "out": np.round(sim["output_l"], 1).tolist(),
    }


def gantt(ax, lines, title):
    colors = {"production": "#4caf50", "washing": "#2196f3", "idle": "#eeeeee"}
    for i, l in enumerate(lines):
        mode = l["mode"]
        for t in range(STEPS_DAY):
            if mode[t] != "idle":
                ax.barh(i, 1 / STEPS_H, left=t / STEPS_H, color=colors[mode[t]], height=0.6)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Линия 1", "Линия 2"])
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 2))
    for a, b, c in [(7, 18, "#fff8e1"), (18, 23, "#ffebee")]:
        ax.axvspan(a, b, color=c, zorder=0)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(1.5, -0.5)


def main():
    ev = Evaluator()
    summary, schedules = [], {}
    base_table = None
    for key, sc in SCENARIOS.items():
        best, table, q_target, vols = search(sc, ev)
        orig = original_variant(sc, ev, vols)
        orig.update(summarize(orig["lines"], sc, q_target))
        orig["ok"] = orig["ok"] and orig["build_ok"]
        table.to_csv(TABLES / f"variants_{key}.csv", index=False, encoding="utf-8-sig")
        r1 = kpi_rows(orig, q_target, "исходный")
        r2 = kpi_rows(best, q_target, "рекомендуемый")
        for r in (r1, r2):
            r["сценарий"] = sc.name
            r["план, л"] = round(q_target)
            summary.append(r)
        print(f"[{sc.name}] план {q_target:.0f} л, партий {len(vols)}, вариантов {len(table)}, "
              f"допустимых {int(table.ok.sum())}")
        print(f"   исходный: {orig['desc']}, J={orig['J_sim']:.0f}, ограничения: {orig['ok']}")
        if best:
            print(f"   рекомендуемый: {best['desc']}, J прогноз={best['J_pred']:.0f}, "
                  f"J симулятор={best['J_sim']:.0f}")
        schedules[key] = {
            "name": sc.name, "plan_l": round(q_target), "milk_l": sc.milk_l,
            "windows": sc.windows,
            "original": {"desc": orig["desc"], "kpi": r1,
                         "lines": [line_json(l) for l in orig["lines"]]},
            "recommended": None if best is None else {
                "desc": best["desc"], "kpi": r2, "lines": [line_json(l) for l in best["lines"]]},
        }
        if key == "base":
            base_table = (orig, best)

    summ = pd.DataFrame(summary)
    cols = ["сценарий", "режим", "описание"] + [c for c in summ.columns
                                                if c not in ("сценарий", "режим", "описание")]
    summ[cols].to_csv(TABLES / "scenarios_summary.csv", index=False, encoding="utf-8-sig")

    with open(TABLES / "schedules.json", "w", encoding="utf-8") as fh:
        json.dump(schedules, fh, ensure_ascii=False)

    # Гант: исходный и рекомендуемый для базового сценария и простоя линии
    fig, ax = plt.subplots(4, 1, figsize=(11, 6.5), sharex=True)
    orig, best = base_table
    gantt(ax[0], orig["lines"], f"Базовый, исходный: {orig['desc']}")
    gantt(ax[1], best["lines"], f"Базовый, рекомендуемый: {best['desc']}")
    sd = schedules["downtime"]
    ev2 = Evaluator()
    d_orig = [{"mode": np.array(x["plan_mode"])} for x in sd["original"]["lines"]]
    d_best = [{"mode": np.array(x["plan_mode"])} for x in sd["recommended"]["lines"]]
    gantt(ax[2], d_orig, f"Простой линии 1 (09-13), исходный: {sd['original']['desc']}")
    ax[2].axvspan(9, 13, ymin=0.5, ymax=1, color="red", alpha=0.25)
    gantt(ax[3], d_best, f"Простой линии 1 (09-13), рекомендуемый: {sd['recommended']['desc']}")
    ax[3].axvspan(9, 13, ymin=0.5, ymax=1, color="red", alpha=0.25)
    ax[3].set_xlabel("час суток")
    fig.legend(handles=[Patch(color="#4caf50", label="производство"),
                        Patch(color="#2196f3", label="мойка CIP"),
                        Patch(color="#fff8e1", label="дневной тариф"),
                        Patch(color="#ffebee", label="пиковый тариф")],
               loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "09_schedules.png", dpi=120)
    plt.close(fig)

    # затраты по сценариям
    s2 = summ[summ["Затраты, тг (симулятор)"].notna()]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(dict.fromkeys(summ["сценарий"]))
    x = np.arange(len(names))
    for i, (mode, c) in enumerate([("исходный", "tab:gray"), ("рекомендуемый", "tab:green")]):
        vals = []
        for n in names:
            r = s2[(s2["сценарий"] == n) & (s2["режим"] == mode)]
            vals.append(r["Затраты, тг (симулятор)"].iloc[0] if len(r) else 0)
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=c, label=mode)
        for b, n in zip(bars, names):
            r = summ[(summ["сценарий"] == n) & (summ["режим"] == mode)]
            if len(r) and r["Выполнение ограничений"].iloc[0] == "нет":
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), "ограничения\nнарушены",
                        ha="center", va="bottom", fontsize=7, color="red")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("J, тг (симулятор)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Затраты на энергию и воду за сутки")
    fig.tight_layout()
    fig.savefig(FIG / "10_scenarios_cost.png", dpi=120)
    plt.close(fig)

    reschedule(ev)


def reschedule(ev):
    """Сценарий 'Изменение расписания': тот же план, переносим время запуска."""
    sc = SCENARIOS["base"]
    vols, q_target = batches_for(sc.plan_l, sc.milk_l)
    empty = build_line([], 5000, 6, [(6, 24)])
    l2 = ev.line(2, *empty[:2])
    rows = []
    for st in [6, 7, 8, 9, 10]:
        m, f, ok = build_line(vols, 5500, st, [(6, 24)])
        l1 = ev.line(1, m, f)
        s = summarize([l1, l2], sc, q_target)
        end = np.where(m != "idle")[0].max() + 1
        peak = float(((m == "production") & (PRICE == 41.0)).sum() / STEPS_H)
        rows.append({"запуск": f"{st:02d}:00", "окончание мойки": f"{end // STEPS_H:02d}:{end % STEPS_H * 5:02d}",
                     "часов производства в пиковой зоне": peak,
                     "энергия, кВт·ч": round(s["E_sim"], 1), "вода, л": round(s["W_sim"]),
                     "J прогноз, тг": round(s["J_pred"]), "J симулятор, тг": round(s["J_sim"]),
                     "план выполнен": "да" if s["ok"] and ok else "нет"})
    # перенос части партий (последние 4) на вторую линию с утра
    m1, f1, _ = build_line(vols[:-4], 5500, 7, [(6, 24)])
    m2, f2, _ = build_line(vols[-4:], 5500, 6, [(6, 24)])
    s = summarize([ev.line(1, m1, f1), ev.line(2, m2, f2)], sc, q_target)
    end = max(np.where(m1 != "idle")[0].max(), np.where(m2 != "idle")[0].max()) + 1
    rows.append({"запуск": "07:00 + 4 партии на линии 2 с 06:00",
                 "окончание мойки": f"{end // STEPS_H:02d}:{end % STEPS_H * 5:02d}",
                 "часов производства в пиковой зоне": float(((m1 == "production") & (PRICE == 41.0)).sum() / STEPS_H),
                 "энергия, кВт·ч": round(s["E_sim"], 1), "вода, л": round(s["W_sim"]),
                 "J прогноз, тг": round(s["J_pred"]), "J симулятор, тг": round(s["J_sim"]),
                 "план выполнен": "да" if s["ok"] else "нет"})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "scenario_reschedule.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()

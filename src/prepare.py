"""
Этап 2. Подготовка данных: проверка порядка, дублей и пропусков,
графики, выделение режимов, хронологическое разбиение 70/15/15.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_RAW, DATA_CLEAN, FIG, TABLES, MODE_RU

SENSORS = ["milk_flow", "inlet_temperature", "process_temperature", "pressure",
           "equipment_load", "ambient_temperature"]


def check_raw(df):
    """Сводка по качеству исходной выгрузки."""
    ts = pd.to_datetime(df["timestamp"])
    info = {
        "строк в выгрузке": len(df),
        "нарушений порядка времени": int((ts.diff().dt.total_seconds() < 0).sum()),
        "полных дублей строк": int(df.duplicated().sum()),
        "дублей метки времени": int(ts.duplicated().sum()),
    }
    for col in df.columns:
        k = int(df[col].isna().sum())
        if k and col != "batch_id":
            info[f"пропусков в {col}"] = k
    return info


def clean(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates()
    df = df.drop_duplicates(subset="timestamp", keep="first")
    # восстанавливаем равномерную сетку 5 мин, пропавшие записи станут NaN
    full = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="5min")
    lost = len(full) - len(df)
    df = df.set_index("timestamp").reindex(full)
    df.index.name = "timestamp"
    df["batch_id"] = df["batch_id"].fillna("")
    df["product_type"] = df["product_type"].fillna("pasteurized_milk")
    # плановые данные (сменное задание) берём из соседнего интервала
    df["plan_mode"] = df["plan_mode"].ffill()
    df["plan_flow"] = df["plan_flow"].ffill()
    df["anomaly"] = df["anomaly"].fillna(0).astype(int)
    return df.reset_index(), lost


def split_points(n):
    """Границы хронологического разбиения 70/15/15."""
    return int(n * 0.70), int(n * 0.85)


def fill_missing(df, train_end):
    """Заполнение пропусков. ffill использует только прошлое, медианы
    берутся только по обучающей части."""
    df = df.copy()
    df["electricity_raw"] = df["electricity_kwh"]   # цель с пропусками оставляем как есть
    df["water_raw"] = df["water_l"]
    cols = SENSORS + ["electricity_kwh", "water_l", "output_l", "downtime_min"]
    df[cols] = df[cols].ffill(limit=3)
    med = df.iloc[:train_end][cols].median()
    df[cols] = df[cols].fillna(med)
    # режим работы: если пропал, восстанавливаем по расходу и воде
    m = df["operating_mode"].isna()
    df.loc[m, "operating_mode"] = rule_mode(df.loc[m])
    return df


def rule_mode(df):
    """Простое правило определения режима по измерениям."""
    return np.where(df["milk_flow"] > 500, "production",
                    np.where(df["water_l"] > 300, "washing", "idle"))


def plots(df, train_end, val_end):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    # три дня подробно
    part = df[(df.timestamp >= "2026-10-06") & (df.timestamp < "2026-10-09")]
    fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(part.timestamp, part.milk_flow, lw=0.8)
    ax[0].set_ylabel("Сырьё, л/ч")
    ax[1].plot(part.timestamp, part.electricity_kwh, lw=0.8, color="tab:red")
    ax[1].set_ylabel("Энергия, кВт·ч")
    ax[2].plot(part.timestamp, part.water_l, lw=0.8, color="tab:blue")
    ax[2].set_ylabel("Вода, л")
    ax[3].plot(part.timestamp, part.output_l, lw=0.8, color="tab:green")
    ax[3].set_ylabel("Выпуск, л")
    colors = {"production": "#d9f2d9", "washing": "#d9e6f7", "idle": "white"}
    for a in ax:
        for mode, c in colors.items():
            if mode == "idle":
                continue
            a.fill_between(part.timestamp, 0, 1, where=part.operating_mode == mode,
                           color=c, transform=a.get_xaxis_transform(), step="mid")
        a.grid(alpha=0.3)
    ax[0].set_title("Измерения за 06.10 - 08.10 (зелёный фон: производство, синий: мойка CIP)")
    fig.tight_layout()
    fig.savefig(FIG / "01_raw_3days.png", dpi=120)
    plt.close(fig)

    # суточные суммы за весь период
    day = df.set_index("timestamp").resample("D").agg(
        {"milk_flow": lambda s: s.sum() / 12, "electricity_kwh": "sum",
         "water_l": "sum", "output_l": "sum"})
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    items = [("milk_flow", "Сырьё, л/сут"), ("output_l", "Выпуск, л/сут"),
             ("electricity_kwh", "Энергия, кВт·ч/сут"), ("water_l", "Вода, л/сут")]
    t1, t2 = df.timestamp.iloc[train_end], df.timestamp.iloc[val_end]
    for a, (c, lab) in zip(ax.ravel(), items):
        a.bar(day.index, day[c], width=0.8)
        a.axvline(t1, color="k", ls="--", lw=1)
        a.axvline(t2, color="k", ls="--", lw=1)
        a.set_title(lab)
        a.grid(alpha=0.3)
        a.tick_params(axis="x", rotation=45)
    fig.suptitle("Суточные показатели линии 1 (пунктир: границы train / val / test)")
    fig.tight_layout()
    fig.savefig(FIG / "02_daily_totals.png", dpi=120)
    plt.close(fig)

    # энергия по режимам
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for mode in ["production", "idle", "washing"]:
        s = df.loc[df.operating_mode == mode, "electricity_kwh"]
        ax[0].hist(s, bins=60, alpha=0.6, label=MODE_RU[mode])
    ax[0].set_xlabel("кВт·ч за 5 мин")
    ax[0].legend()
    ax[0].set_title("Распределение энергии по режимам")
    p = df[df.operating_mode == "production"]
    ax[1].scatter(p.milk_flow, p.electricity_kwh, s=3, alpha=0.3)
    ax[1].set_xlabel("Расход сырья, л/ч")
    ax[1].set_ylabel("кВт·ч за 5 мин")
    ax[1].set_title("Производство: энергия от расхода")
    fig.tight_layout()
    fig.savefig(FIG / "03_modes_energy.png", dpi=120)
    plt.close(fig)


def main():
    raw = pd.read_csv(DATA_RAW)
    info = check_raw(raw)
    df, lost = clean(raw)
    info["восстановлено пропавших интервалов"] = lost
    info["строк после очистки"] = len(df)
    train_end, val_end = split_points(len(df))
    df = fill_missing(df, train_end)

    # проверка правила выделения режимов
    pred = rule_mode(df)
    agree = (pred == df["operating_mode"]).mean()
    info["совпадение правила режимов с журналом, %"] = round(agree * 100, 2)

    share = df["operating_mode"].value_counts(normalize=True) * 100
    for k, v in share.items():
        info[f"доля режима '{MODE_RU[k]}', %"] = round(v, 1)

    df["split"] = "test"
    df.loc[:train_end - 1, "split"] = "train"
    df.loc[train_end:val_end - 1, "split"] = "val"
    for s in ["train", "val", "test"]:
        part = df[df.split == s]
        info[f"{s}: период"] = f"{part.timestamp.min():%d.%m %H:%M} - {part.timestamp.max():%d.%m %H:%M} ({len(part)} строк)"

    DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_CLEAN, index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.Series(info, name="значение").to_csv(TABLES / "data_quality.csv", encoding="utf-8-sig")
    plots(df, train_end, val_end)
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

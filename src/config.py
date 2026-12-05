# Общие параметры лабораторной работы.
# Продукт: пастеризованное молоко 2,5% (учебная технологическая карта, см. REPORT.md)

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw" / "milk_line_raw.csv"
DATA_CLEAN = ROOT / "data" / "processed" / "milk_line_clean.csv"
ANOMALY_LOG = ROOT / "data" / "raw" / "anomaly_events.csv"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = RESULTS / "models"
VR_DATA = ROOT / "vr" / "data"

SEED = 42

# временная сетка
STEP_MIN = 5                  # шаг наблюдений, мин
STEPS_H = 60 // STEP_MIN      # 12 интервалов в часе
STEPS_DAY = 24 * STEPS_H      # 288 интервалов в сутках
N_DAYS = 35                   # длина истории (35 * 288 = 10080 наблюдений)
START_DATE = "2026-10-01"

# технологическая карта (учебная)
FLOW_NOMINAL = 6000           # паспортная производительность ПОУ, л/ч
FLOW_MIN = 4000               # допустимый диапазон производительности
FLOW_MAX = 6000
PAST_TEMP = 76.0              # температура пастеризации, °C
PAST_TEMP_LOW = 74.0          # допуск по техкарте
PAST_TEMP_HIGH = 78.0
HOLD_SEC = 20                 # выдержка, с (в модели не меняется)
COOL_TEMP_MAX = 6.0           # температура после охлаждения не выше, °C
CIP_MAX_RUN_H = 8             # мойка не реже чем через 8 ч работы
CIP_STEPS = 12                # длительность мойки CIP 60 мин
CHANGEOVER_STEPS = 2          # переход между партиями 10 мин
BATCH_VOLUME = 5000           # объём партии сырья, л
LOSS = 0.005                  # технологические потери 0,5%

# энергетическая модель линии (одинаковая для линий 1 и 2)
P_FIX = 20.0                  # кВт, постоянная часть при работе (насосы, автоматика)
P_A = 0.004                   # кВт на л/ч (гомогенизатор, насосы)
P_B = 1.0e-6                  # квадратичная часть, кВт/(л/ч)^2
K_AMB = 0.15                  # влияние температуры в цехе на холодильную машину
K_IN = 0.5                    # влияние температуры сырья на входе
P_START = 10.0                # дополнительная мощность в первом интервале партии
P_IDLE = 8.0                  # ожидание
P_CIP = 32.0                  # мойка

# тарифы (условные)
WATER_PRICE = 0.40            # тг/л (вода + стоки, 400 тг/м3)


def electricity_price(hour):
    """Цена электроэнергии по зонам суток, тг/кВт*ч."""
    if 7 <= hour < 18:
        return 30.0   # дневная зона
    if 18 <= hour < 23:
        return 41.0   # пиковая зона
    return 18.0       # ночная зона


MODE_RU = {"production": "производство", "idle": "ожидание", "washing": "мойка"}

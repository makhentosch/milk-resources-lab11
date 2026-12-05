"""
Запуск всей цепочки: данные -> подготовка -> модели -> отклонения -> сценарии -> JSON для цеха.
    python run_all.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from config import FIG, TABLES, MODELS  # noqa: E402

for d in (FIG, TABLES, MODELS):
    d.mkdir(parents=True, exist_ok=True)

import generate_data, prepare, ml_models, lstm_model, evaluate, anomaly, scenarios, export_vr  # noqa: E402

steps = [
    ("Генерация синтетических данных", generate_data.main),
    ("Этап 2. Подготовка данных", prepare.main),
    ("Этап 3. Модели машинного обучения", ml_models.main),
    ("Этап 4. LSTM", lstm_model.main),
    ("Сравнение моделей", evaluate.main),
    ("Этап 5. Обнаружение отклонений", lambda: anomaly.extra_consumption_scenario(anomaly.main())),
    ("Этап 6. Рекомендации и сценарии", scenarios.main),
    ("Экспорт в виртуальный цех", export_vr.main),
]

t0 = time.time()
for name, fn in steps:
    print(f"\n===== {name} =====")
    fn()
print(f"\nГотово за {time.time() - t0:.0f} с. Виртуальный цех: python vr/serve.py")

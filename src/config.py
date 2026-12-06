"""Общие настройки проекта FlightDelay AI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BTS_DIR = RAW_DIR / "bts"
IEM_DIR = RAW_DIR / "iem"
MENDELEY_DIR = RAW_DIR / "mendeley"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

YEAR = 2023  # тот же год, что и в Mendeley-датасете

# 15 крупнейших аэропортов США по числу вылетов + их часовые пояса.
# Время в BTS — местное, METAR в IEM — UTC, поэтому tz нужен для сведения.
AIRPORTS = {
    "ATL": "America/New_York",
    "DFW": "America/Chicago",
    "DEN": "America/Denver",
    "ORD": "America/Chicago",
    "LAX": "America/Los_Angeles",
    "CLT": "America/New_York",
    "LAS": "America/Los_Angeles",
    "PHX": "America/Phoenix",
    "MCO": "America/New_York",
    "SEA": "America/Los_Angeles",
    "JFK": "America/New_York",
    "EWR": "America/New_York",
    "SFO": "America/Los_Angeles",
    "BOS": "America/New_York",
    "LGA": "America/New_York",
}

HORIZON_H = 3      # прогноз делается за 3 часа до планового вылета
SEQ_STEPS_STORED = 6  # в датасете храним 6 часовых шагов (можно сравнить окна 3ч и 6ч)
SEQ_STEPS = 3      # основное окно: 3 часа наблюдений до момента прогноза
DELAY_THRESHOLD = 15  # DEP_DEL15 по определению BTS: задержка >= 15 минут

# Хронологическое разбиение
TRAIN_END = "2023-09-01"  # train: янв–авг
VAL_END = "2023-11-01"    # val: сен–окт, test: ноя–дек

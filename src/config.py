"""
Конфигурация проекта: пути, периоды загрузки, параметры источников.
"""

import os
from pathlib import Path


# ============================================================
# ПУТИ
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

M5_DIR = RAW_DIR / "m5"
FRED_DIR = RAW_DIR / "fred"
NEWS_DIR = RAW_DIR / "news"

PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
LOGS_DIR = DATA_DIR / "logs"

# Исходные файлы M5
SALES_FILE = M5_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = M5_DIR / "calendar.csv"
PRICES_FILE = M5_DIR / "sell_prices.csv"

# Итоговые файлы
OUTPUT_CSV = PROCESSED_DIR / "retail_weekly.csv"
OUTPUT_PARQUET = PROCESSED_DIR / "retail_weekly.parquet"
NEWS_WEEKLY_CSV = PROCESSED_DIR / "news_weekly.csv"

# Журналы
LOAD_LOG_FILE = LOGS_DIR / "load_log.csv"
PIPELINE_LOG_FILE = LOGS_DIR / "pipeline.log"


# ============================================================
# ПЕРИОДЫ
#
# История: всё до конца 2015 года включительно.
# 2016 год поступает в систему как «новые данные».
# Неделя относится к периоду по дате своего НАЧАЛА.
# ============================================================

HISTORY_START = "2011-01-29"
HISTORY_END = "2015-12-31"

UPDATE_START = "2016-01-01"
UPDATE_END = "2016-06-19"

# Ключ витрины: одна строка = неделя × категория × магазин
KEY_COLUMNS = ["wm_yr_wk", "cat_id", "store_id"]

# Сколько дней должно быть в неделе, чтобы она считалась полной
FULL_WEEK_DAYS = 7


# ============================================================
# ИСТОЧНИК 2. FRED (CPI Food at Home)
# ============================================================

FRED_SERIES_ID = "CUSR0000SAF11"
FRED_FILE = FRED_DIR / f"{FRED_SERIES_ID}.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


# ============================================================
# ИСТОЧНИК 3. НОВОСТИ — The Guardian Open Platform API
# ============================================================

def _load_env_file():
    """
    Простейшая загрузка .env из корня проекта
    (без внешней библиотеки python-dotenv).
    """
    env_file = BASE_DIR / ".env"

    if not env_file.exists():
        return

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

GUARDIAN_API_URL = "https://content.guardianapis.com/search"

# Ключ берётся из переменной окружения или файла .env.
# "test" — публичный демонстрационный ключ Guardian (с жёсткими лимитами).
GUARDIAN_API_KEY = os.getenv("GUARDIAN_API_KEY", "test")

# Максимальный размер страницы в Guardian API
GUARDIAN_PAGE_SIZE = 200

# Пауза между запросами (сек), чтобы не упираться в лимит 1 запрос/сек
GUARDIAN_PAUSE_SEC = 1.1

# Повторы при ошибках сети / 429 / 5xx
GUARDIAN_MAX_RETRIES = 4

# Тематики новостей.
# Ключ словаря — короткое имя темы, используется в названиях столбцов.
NEWS_TOPICS = {
    # Новости о самой торговой сети
    "walmart": "walmart",

    # Цены на продукты — связаны с категорией FOODS и CPI
    "food_prices": '"food prices" OR "grocery prices" OR "food inflation"',

    # Потребительская активность в США
    "us_consumer": '"consumer spending" OR "retail sales" OR "consumer confidence"',
}


# ============================================================
# СОЗДАНИЕ КАТАЛОГОВ
# ============================================================

def ensure_dirs():
    for path in [
        M5_DIR,
        FRED_DIR,
        NEWS_DIR,
        PROCESSED_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)

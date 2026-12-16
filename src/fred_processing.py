"""
Источник 2. FRED — индекс потребительских цен на продукты
для домашнего потребления (CPI Food at Home, CUSR0000SAF11).

Данные скачиваются автоматически по HTTP (без ключа).
Если сети нет — используется ранее сохранённый файл из data/raw/fred.
"""

from io import StringIO

import pandas as pd
import requests

from config import FRED_DIR, FRED_FILE, FRED_SERIES_ID, FRED_URL
from load_log import get_logger, section, log_load


logger = get_logger()


def download_fred(offline=False, timeout=30):

    section(logger, "6. ЗАГРУЗКА FRED CPI")

    if offline:
        logger.info("Режим offline: используется локальный файл FRED.")
        return

    try:
        response = requests.get(
            FRED_URL,
            params={"id": FRED_SERIES_ID},
            timeout=timeout,
        )
        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text))

        if df.shape[1] < 2 or len(df) == 0:
            raise ValueError("Пустой или некорректный ответ FRED")

        FRED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(FRED_FILE, index=False)

        logger.info(f"FRED обновлён: {len(df):,} строк -> {FRED_FILE}")

        log_load(
            source="fred_cpi",
            operation="download",
            rows=len(df),
            message=FRED_URL,
        )

    except Exception as error:

        logger.warning(
            f"Не удалось скачать FRED ({error}). "
            f"Используется локальный файл."
        )

        log_load(
            source="fred_cpi",
            operation="download",
            status="warning",
            message=f"ошибка загрузки, используется локальный файл: {error}",
        )


def _find_fred_file():
    """
    На случай, если папка называется Fred, а не fred
    (на Linux регистр важен).
    """

    if FRED_FILE.exists():
        return FRED_FILE

    alt = FRED_DIR.parent / "Fred" / FRED_FILE.name

    if alt.exists():
        return alt

    raise FileNotFoundError(
        f"Не найден файл FRED: {FRED_FILE}. "
        f"Запусти без --offline, чтобы скачать его."
    )


def prepare_fred():

    path = _find_fred_file()

    fred = pd.read_csv(path)

    # Новый формат FRED: observation_date; старый: DATE
    date_col = "observation_date" if "observation_date" in fred.columns else "DATE"

    fred = fred.rename(columns={
        date_col: "observation_date",
        FRED_SERIES_ID: "cpi_food_home",
    })

    fred["observation_date"] = pd.to_datetime(fred["observation_date"], errors="coerce")

    # В FRED пропуск иногда записан как "."
    fred["cpi_food_home"] = pd.to_numeric(fred["cpi_food_home"], errors="coerce")

    fred = (
        fred
        .dropna(subset=["observation_date"])
        .sort_values("observation_date")
        .reset_index(drop=True)
    )

    logger.info(
        f"Период FRED: {fred['observation_date'].min().date()} — "
        f"{fred['observation_date'].max().date()}"
    )
    logger.info(f"Пропусков CPI: {fred['cpi_food_home'].isna().sum()}")

    log_load(
        source="fred_cpi",
        operation="read",
        rows=len(fred),
        period_start=fred["observation_date"].min().date(),
        period_end=fred["observation_date"].max().date(),
    )

    return fred


def merge_fred(weekly, fred):
    """
    CPI месячный -> каждой неделе присваивается CPI месяца,
    в котором начинается неделя.
    """

    section(logger, "7. ПРИСОЕДИНЕНИЕ CPI ПО МЕСЯЦУ НАЧАЛА НЕДЕЛИ")

    fred = fred.copy()

    fred["year"] = fred["observation_date"].dt.year
    fred["month"] = fred["observation_date"].dt.month

    fred_monthly = (
        fred[["year", "month", "cpi_food_home"]]
        .dropna()
        .drop_duplicates(subset=["year", "month"], keep="last")
        .astype({"year": int, "month": int})
    )

    weekly = weekly.drop(columns=["cpi_food_home"], errors="ignore")

    weekly = weekly.merge(
        fred_monthly,
        on=["year", "month"],
        how="left",
        validate="many_to_one",
    )

    missing = weekly["cpi_food_home"].isna().sum()

    logger.info(f"Пропусков CPI после объединения: {missing:,}")

    if missing:
        # Если CPI за последний месяц ещё не опубликован —
        # берём последнее известное значение
        weekly = weekly.sort_values("week_start")
        weekly["cpi_food_home"] = weekly["cpi_food_home"].ffill()
        logger.warning("Пропуски CPI заполнены последним известным значением.")

    return weekly

"""
Источник 1. M5 Forecasting (Walmart): календарь, продажи, цены.

Результат — недельные продажи по связке
категория × магазин × штат с ценовыми и календарными признаками.
"""

import numpy as np
import pandas as pd

from config import (
    CALENDAR_FILE,
    SALES_FILE,
    PRICES_FILE,
    FULL_WEEK_DAYS,
)
from load_log import get_logger, section, log_load


logger = get_logger()


EVENT_TYPES = ["National", "Religious", "Cultural", "Sporting"]


# ============================================================
# 1. КАЛЕНДАРЬ
# ============================================================

def load_calendar():

    section(logger, "1. ЗАГРУЗКА CALENDAR")

    calendar = pd.read_csv(CALENDAR_FILE, low_memory=False)

    calendar["date"] = pd.to_datetime(calendar["date"], errors="coerce")

    bad_dates = calendar["date"].isna().sum()

    if bad_dates:
        logger.warning(f"Некорректных дат в календаре: {bad_dates}")

    calendar = calendar.dropna(subset=["date"])

    calendar["wm_yr_wk"] = calendar["wm_yr_wk"].astype("int32")

    logger.info(f"Строк: {len(calendar):,}")
    logger.info(
        f"Период календаря: "
        f"{calendar['date'].min().date()} — {calendar['date'].max().date()}"
    )

    log_load(
        source="m5_calendar",
        operation="read",
        rows=len(calendar),
        period_start=calendar["date"].min().date(),
        period_end=calendar["date"].max().date(),
    )

    return calendar


def build_week_table(calendar):
    """
    Справочник недель M5: wm_yr_wk -> начало, конец недели.
    Неделя M5 начинается в субботу.
    """

    weeks = (
        calendar
        .groupby("wm_yr_wk", as_index=False)
        .agg(
            week_start=("date", "min"),
            week_end=("date", "max"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    return weeks


def select_weeks(weeks, start, end):
    """
    Недели, у которых дата НАЧАЛА попадает в [start, end].
    Так неделя целиком относится к одному периоду
    и не разрывается на границе года.
    """

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    mask = (weeks["week_start"] >= start) & (weeks["week_start"] <= end)

    return weeks.loc[mask].copy()


# ============================================================
# 2. ПРОДАЖИ
# ============================================================

def prepare_sales(calendar, week_ids):
    """
    Читает sales_train_evaluation.csv, агрегирует до
    категория × магазин × штат, переводит в длинный формат
    и оставляет только нужные недели.
    """

    section(logger, "2. ОБРАБОТКА ПРОДАЖ")

    columns = pd.read_csv(SALES_FILE, nrows=0).columns.tolist()

    day_columns = [col for col in columns if col.startswith("d_")]

    # Оставляем только дни выбранных недель — так меньше памяти
    calendar_period = calendar[calendar["wm_yr_wk"].isin(week_ids)]

    needed_days = [
        d for d in day_columns
        if d in set(calendar_period["d"])
    ]

    logger.info(f"Дневных столбцов в файле: {len(day_columns)}")
    logger.info(f"Дневных столбцов в выбранном периоде: {len(needed_days)}")

    if not needed_days:
        raise ValueError(
            "В файле продаж нет дней за выбранный период."
        )

    id_columns = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

    dtype_dict = {col: "category" for col in id_columns}

    for col in needed_days:
        dtype_dict[col] = "int16"

    logger.info("Загрузка sales_train_evaluation.csv...")

    sales = pd.read_csv(
        SALES_FILE,
        usecols=id_columns + needed_days,
        dtype=dtype_dict,
    )

    logger.info(f"Загруженная форма: {sales.shape}")

    # --------------------------------------------------------
    # Проверки исходных данных
    # --------------------------------------------------------

    missing_values = int(sales[needed_days].isna().sum().sum())
    negative_values = int((sales[needed_days] < 0).sum().sum())

    logger.info(f"Пропусков в продажах: {missing_values}")
    logger.info(f"Отрицательных значений продаж: {negative_values}")

    if negative_values:
        # Продажи не могут быть отрицательными — заменяем на 0
        sales[needed_days] = sales[needed_days].clip(lower=0)

    # --------------------------------------------------------
    # Справочник item -> category (нужен для цен)
    # --------------------------------------------------------

    item_mapping = (
        sales[["item_id", "dept_id", "cat_id"]]
        .drop_duplicates()
        .copy()
    )

    # --------------------------------------------------------
    # Агрегация: категория × магазин × штат
    # --------------------------------------------------------

    sales_grouped = (
        sales
        .groupby(["cat_id", "store_id", "state_id"], observed=True)[needed_days]
        .sum()
        .reset_index()
    )

    rows_loaded = len(sales)

    del sales

    logger.info(f"После агрегации по категориям и магазинам: {sales_grouped.shape}")

    # --------------------------------------------------------
    # Широкий формат -> длинный
    # --------------------------------------------------------

    sales_long = sales_grouped.melt(
        id_vars=["cat_id", "store_id", "state_id"],
        value_vars=needed_days,
        var_name="d",
        value_name="sales",
    )

    del sales_grouped

    for col in ["cat_id", "store_id", "state_id"]:
        sales_long[col] = sales_long[col].astype(str)

    # --------------------------------------------------------
    # Присоединяем календарь
    # --------------------------------------------------------

    calendar_columns = [
        "d", "date", "wm_yr_wk",
        "event_name_1", "event_type_1",
        "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI",
    ]

    sales_long = sales_long.merge(
        calendar_period[calendar_columns],
        on="d",
        how="left",
    )

    unmatched = sales_long["date"].isna().sum()

    if unmatched:
        logger.warning(f"Дней без соответствия в календаре: {unmatched}")
        sales_long = sales_long.dropna(subset=["date"])

    # --------------------------------------------------------
    # SNAP для своего штата
    # --------------------------------------------------------

    sales_long["snap"] = np.select(
        [
            sales_long["state_id"] == "CA",
            sales_long["state_id"] == "TX",
            sales_long["state_id"] == "WI",
        ],
        [
            sales_long["snap_CA"],
            sales_long["snap_TX"],
            sales_long["snap_WI"],
        ],
        default=0,
    ).astype("int8")

    # --------------------------------------------------------
    # События
    # --------------------------------------------------------

    sales_long["is_event"] = (
        sales_long["event_name_1"].notna()
        | sales_long["event_name_2"].notna()
    ).astype("int8")

    for event_type in EVENT_TYPES:
        sales_long[f"event_{event_type.lower()}"] = (
            (sales_long["event_type_1"] == event_type)
            | (sales_long["event_type_2"] == event_type)
        ).astype("int8")

    logger.info(
        f"Период продаж: "
        f"{sales_long['date'].min().date()} — {sales_long['date'].max().date()}"
    )
    logger.info(f"Размер длинной таблицы: {sales_long.shape}")

    log_load(
        source="m5_sales",
        operation="read_aggregate",
        rows=rows_loaded,
        period_start=sales_long["date"].min().date(),
        period_end=sales_long["date"].max().date(),
        message=f"дней: {len(needed_days)}, отрицательных значений: {negative_values}",
    )

    return sales_long, item_mapping


def aggregate_sales_weekly(sales_long):
    """
    Дневные продажи -> недельные.
    """

    section(logger, "3. НЕДЕЛЬНАЯ АГРЕГАЦИЯ ПРОДАЖ")

    agg = {
        "sales": ("sales", "sum"),
        "event_days": ("is_event", "sum"),
        "snap_days": ("snap", "sum"),
        "days_in_week": ("date", "nunique"),
    }

    for event_type in EVENT_TYPES:
        col = f"event_{event_type.lower()}"
        agg[f"{col}_days"] = (col, "sum")

    weekly = (
        sales_long
        .groupby(["wm_yr_wk", "cat_id", "store_id", "state_id"], as_index=False)
        .agg(**agg)
    )

    weekly["wm_yr_wk"] = weekly["wm_yr_wk"].astype("int32")

    logger.info(f"Недельных строк: {len(weekly):,}")

    return weekly


def drop_incomplete_weeks(weekly):
    """
    Неполные недели (например, последняя неделя M5 — 2 дня)
    искажают недельный объём продаж, поэтому убираем их.
    """

    incomplete = weekly[weekly["days_in_week"] < FULL_WEEK_DAYS]

    if len(incomplete):

        weeks = sorted(int(w) for w in incomplete["wm_yr_wk"].unique())

        logger.warning(
            f"Удалены неполные недели: {weeks} "
            f"({len(incomplete)} строк)"
        )

        log_load(
            source="m5_sales",
            operation="drop_incomplete_weeks",
            status="warning",
            rows=len(incomplete),
            message=f"недели: {weeks}",
        )

    return weekly[weekly["days_in_week"] >= FULL_WEEK_DAYS].copy()


# ============================================================
# 3. ЦЕНЫ
# ============================================================

def prepare_prices(item_mapping, week_ids, chunk_size=500_000):

    section(logger, "4. ОБРАБОТКА ЦЕН")

    item_to_category = dict(
        zip(
            item_mapping["item_id"].astype(str),
            item_mapping["cat_id"].astype(str),
        )
    )

    week_ids = set(int(w) for w in week_ids)

    chunks = []
    rows_total = 0
    rows_bad_price = 0
    rows_no_category = 0

    logger.info(f"Чтение sell_prices.csv частями по {chunk_size:,} строк...")

    for number, chunk in enumerate(
        pd.read_csv(
            PRICES_FILE,
            chunksize=chunk_size,
            dtype={
                "store_id": "string",
                "item_id": "string",
                "wm_yr_wk": "int32",
                "sell_price": "float32",
            },
        ),
        start=1,
    ):

        rows_total += len(chunk)

        chunk = chunk[chunk["wm_yr_wk"].isin(week_ids)]

        if chunk.empty:
            continue

        # Цена должна быть положительной
        bad = chunk["sell_price"].isna() | (chunk["sell_price"] <= 0)
        rows_bad_price += int(bad.sum())
        chunk = chunk[~bad]

        chunk = chunk.assign(
            cat_id=chunk["item_id"].astype(str).map(item_to_category)
        )

        no_cat = chunk["cat_id"].isna()
        rows_no_category += int(no_cat.sum())
        chunk = chunk[~no_cat]

        aggregated = (
            chunk
            .groupby(["store_id", "cat_id", "wm_yr_wk"], as_index=False)
            .agg(
                price_sum=("sell_price", "sum"),
                price_count=("sell_price", "count"),
                min_price=("sell_price", "min"),
                max_price=("sell_price", "max"),
            )
        )

        chunks.append(aggregated)

        logger.info(f"Часть {number}: в периоде {len(chunk):,} строк")

    if not chunks:
        raise ValueError("Нет цен за выбранный период.")

    prices = pd.concat(chunks, ignore_index=True)

    # Одна комбинация могла встретиться в нескольких частях
    prices = (
        prices
        .groupby(["store_id", "cat_id", "wm_yr_wk"], as_index=False)
        .agg(
            price_sum=("price_sum", "sum"),
            price_count=("price_count", "sum"),
            min_price=("min_price", "min"),
            max_price=("max_price", "max"),
        )
    )

    prices["avg_price"] = prices["price_sum"] / prices["price_count"]

    prices = prices.rename(columns={"price_count": "items_on_sale"})
    prices = prices.drop(columns=["price_sum"])

    prices["store_id"] = prices["store_id"].astype(str)
    prices["cat_id"] = prices["cat_id"].astype(str)
    prices["wm_yr_wk"] = prices["wm_yr_wk"].astype("int32")

    logger.info(f"После агрегации цен: {prices.shape}")
    logger.info(f"Отброшено строк с некорректной ценой: {rows_bad_price}")
    logger.info(f"Отброшено строк без категории: {rows_no_category}")

    log_load(
        source="m5_prices",
        operation="read_aggregate",
        rows=rows_total,
        message=(
            f"строк в периоде после агрегации: {len(prices)}, "
            f"некорректных цен: {rows_bad_price}, без категории: {rows_no_category}"
        ),
    )

    return prices


def merge_prices(weekly, prices):

    section(logger, "5. ОБЪЕДИНЕНИЕ ПРОДАЖ И ЦЕН")

    data = weekly.merge(
        prices,
        on=["store_id", "cat_id", "wm_yr_wk"],
        how="left",
        validate="one_to_one",
    )

    logger.info(f"После объединения: {data.shape}")
    logger.info(f"Пропуски avg_price: {data['avg_price'].isna().sum():,}")

    return data


def add_calendar_features(weekly, weeks):
    """
    Даты недели и календарные признаки.
    Год и месяц определяются по НАЧАЛУ недели.
    """

    weekly = weekly.merge(weeks, on="wm_yr_wk", how="left")

    weekly["year"] = weekly["week_start"].dt.year
    weekly["month"] = weekly["week_start"].dt.month
    weekly["week_of_year"] = (
        weekly["week_start"].dt.isocalendar().week.astype(int)
    )

    return weekly

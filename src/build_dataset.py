"""
ОСНОВНОЙ ПРОЦЕСС ОБРАБОТКИ И ПОДГОТОВКИ ДАННЫХ

Собирает недельную аналитическую витрину из трёх источников:
    1. M5 Forecasting (Walmart) — продажи, цены, календарь, SNAP;
    2. FRED — индекс цен на продукты CPI Food at Home (HTTP-загрузка);
    3. The Guardian Open Platform API — новостной фон (REST API).

Режимы запуска:
    initial — первичная загрузка истории (до 2015-12-31 включительно),
              витрина создаётся с нуля;
    update  — поступление новых данных (2016 год): новые недели
              добавляются к витрине, повторная загрузка того же
              периода НЕ создаёт дубликатов (upsert по ключу);
    all     — initial + update подряд (по умолчанию).

Примеры:
    python src/build_dataset.py
    python src/build_dataset.py --mode initial
    python src/build_dataset.py --mode update
    python src/build_dataset.py --mode update --start 2016-01-01 --end 2016-03-31
    python src/build_dataset.py --no-news --offline
"""

import argparse
import time

import pandas as pd

from config import (
    ensure_dirs,
    HISTORY_START,
    HISTORY_END,
    UPDATE_START,
    UPDATE_END,
    KEY_COLUMNS,
    OUTPUT_CSV,
    OUTPUT_PARQUET,
    NEWS_WEEKLY_CSV,
)
from load_log import get_logger, section, log_load
from m5_processing import (
    load_calendar,
    build_week_table,
    select_weeks,
    prepare_sales,
    aggregate_sales_weekly,
    drop_incomplete_weeks,
    prepare_prices,
    merge_prices,
    add_calendar_features,
)
from fred_processing import download_fred, prepare_fred, merge_fred
from news_api import download_news
from news_processing import build_news_weekly, merge_news
from quality import quality_check


logger = get_logger()


FINAL_COLUMN_ORDER = [
    # Ключ и даты
    "wm_yr_wk", "week_start", "week_end", "year", "month", "week_of_year",
    # Разрезы
    "cat_id", "store_id", "state_id",
    # Целевая переменная
    "sales",
    # Цены
    "avg_price", "min_price", "max_price", "items_on_sale",
    # Календарь
    "event_days",
    "event_national_days", "event_religious_days",
    "event_cultural_days", "event_sporting_days",
    "snap_days",
    # Макрофактор
    "cpi_food_home",
]


# ============================================================
# СБОРКА ВИТРИНЫ ЗА ПЕРИОД
# ============================================================

def build_period(start, end, use_news=True, offline=False):

    calendar = load_calendar()
    weeks_all = build_week_table(calendar)
    weeks = select_weeks(weeks_all, start, end)

    if weeks.empty:
        raise ValueError(f"В календаре нет недель, начинающихся в {start} — {end}")

    logger.info(
        f"\nВыбрано недель: {len(weeks)} "
        f"({weeks['week_start'].min().date()} — {weeks['week_end'].max().date()})"
    )

    week_ids = weeks["wm_yr_wk"].tolist()

    # --- Продажи ---------------------------------------------
    sales_long, item_mapping = prepare_sales(calendar, week_ids)

    weekly = aggregate_sales_weekly(sales_long)
    del sales_long

    weekly = drop_incomplete_weeks(weekly)

    # --- Цены ------------------------------------------------
    prices = prepare_prices(item_mapping, week_ids)
    weekly = merge_prices(weekly, prices)
    del prices

    weekly = add_calendar_features(weekly, weeks)
    weekly = fill_price_gaps(weekly)

    # --- FRED ------------------------------------------------
    download_fred(offline=offline)
    fred = prepare_fred()
    weekly = merge_fred(weekly, fred)

    # --- Новости ---------------------------------------------
    news_weekly = None

    if use_news:
        # Новости берём по фактическим границам недель:
        # последняя неделя периода может заканчиваться уже в следующем году
        news_start = weeks["week_start"].min().strftime("%Y-%m-%d")
        news_end = weeks["week_end"].max().strftime("%Y-%m-%d")

        download_news(news_start, news_end, offline=offline, force=not offline)
        news_weekly = build_news_weekly(calendar, weeks, news_start, news_end)
        weekly = merge_news(weekly, news_weekly)

    elif NEWS_WEEKLY_CSV.exists():
        # Новости не запрашиваем, но уже посчитанные признаки сохраняем
        logger.info("Новости не загружаются — используются ранее рассчитанные признаки.")
        weekly = merge_news(weekly, pd.read_csv(NEWS_WEEKLY_CSV))

    weekly = order_columns(weekly)

    return weekly, news_weekly


def fill_price_gaps(weekly):
    """
    Если в какую-то неделю у категории магазина нет цен —
    берём значение соседней недели того же ряда.
    """

    price_cols = ["avg_price", "min_price", "max_price"]

    missing_before = int(weekly["avg_price"].isna().sum())

    if missing_before == 0:
        return weekly

    weekly = weekly.sort_values(["cat_id", "store_id", "week_start"])

    weekly[price_cols] = (
        weekly
        .groupby(["cat_id", "store_id"])[price_cols]
        .transform(lambda s: s.ffill().bfill())
    )

    weekly["items_on_sale"] = weekly["items_on_sale"].fillna(0).astype(int)

    logger.warning(
        f"Пропуски цен заполнены соседними неделями: {missing_before} строк, "
        f"осталось {int(weekly['avg_price'].isna().sum())}"
    )

    return weekly


def order_columns(df):

    first = [c for c in FINAL_COLUMN_ORDER if c in df.columns]
    rest = [c for c in df.columns if c not in first and c != "days_in_week"]

    df = df[first + rest]

    return df.sort_values(["cat_id", "store_id", "week_start"]).reset_index(drop=True)


# ============================================================
# ЧТЕНИЕ / СОХРАНЕНИЕ ВИТРИНЫ
# ============================================================

def load_existing():

    if OUTPUT_PARQUET.exists():
        try:
            return pd.read_parquet(OUTPUT_PARQUET)
        except Exception:
            pass

    if OUTPUT_CSV.exists():
        return pd.read_csv(
            OUTPUT_CSV,
            parse_dates=["week_start", "week_end"],
            dtype={"cat_id": str, "store_id": str, "state_id": str},
        )

    return None


def save_dataset(df):

    section(logger, "СОХРАНЕНИЕ")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    logger.info(f"CSV сохранён: {OUTPUT_CSV}")

    try:
        df.to_parquet(OUTPUT_PARQUET, index=False)
        logger.info(f"Parquet сохранён: {OUTPUT_PARQUET}")

    except ImportError:
        logger.warning("Parquet не сохранён: не установлен pyarrow (pip install pyarrow)")


def upsert(existing, new, key=KEY_COLUMNS):
    """
    Добавление новых строк к витрине без дубликатов.
    Если строка с таким ключом уже есть — она заменяется новой версией.
    """

    if existing is None or existing.empty:
        return new.copy(), len(new), 0

    existing_keys = existing[key].astype(str).agg("|".join, axis=1)
    new_keys = new[key].astype(str).agg("|".join, axis=1)

    replaced = int(new_keys.isin(set(existing_keys)).sum())
    added = len(new) - replaced

    combined = pd.concat([existing, new], ignore_index=True)
    combined = combined.drop_duplicates(subset=key, keep="last")

    return order_columns(combined), added, replaced


def save_news_weekly(news_weekly):

    if news_weekly is None:
        return

    if NEWS_WEEKLY_CSV.exists():
        old = pd.read_csv(NEWS_WEEKLY_CSV)
        news_weekly = (
            pd.concat([old, news_weekly], ignore_index=True)
            .drop_duplicates(subset=["wm_yr_wk"], keep="last")
            .sort_values("wm_yr_wk")
        )

    news_weekly.to_csv(NEWS_WEEKLY_CSV, index=False, encoding="utf-8-sig")
    logger.info(f"Недельные новостные признаки: {NEWS_WEEKLY_CSV}")


# ============================================================
# РЕЖИМЫ
# ============================================================

def run_initial(start, end, use_news, offline):

    logger.info("\n" + "#" * 100)
    logger.info(f"ПЕРВИЧНАЯ ЗАГРУЗКА ИСТОРИИ: {start} — {end}")
    logger.info("#" * 100)

    if NEWS_WEEKLY_CSV.exists():
        NEWS_WEEKLY_CSV.unlink()

    weekly, news_weekly = build_period(start, end, use_news, offline)

    section(logger, "10. ФОРМИРОВАНИЕ ВИТРИНЫ")
    logger.info(f"Витрина создаётся заново: {weekly.shape}")

    quality_check(weekly, mode="initial")
    save_dataset(weekly)
    save_news_weekly(news_weekly)

    log_load(
        source="retail_weekly",
        operation="initial_build",
        rows=len(weekly),
        period_start=start,
        period_end=end,
        message=f"недель: {weekly['wm_yr_wk'].nunique()}",
    )

    return weekly


def run_update(start, end, use_news, offline):

    logger.info("\n" + "#" * 100)
    logger.info(f"ОБНОВЛЕНИЕ: ПОСТУПЛЕНИЕ НОВЫХ ДАННЫХ {start} — {end}")
    logger.info("#" * 100)

    existing = load_existing()

    if existing is None:
        raise FileNotFoundError(
            "Витрина ещё не создана. Сначала запусти --mode initial."
        )

    logger.info(
        f"Текущая витрина: {existing.shape}, "
        f"до {pd.Timestamp(existing['week_end'].max()).date()}"
    )

    new, news_weekly = build_period(start, end, use_news, offline)

    section(logger, "10. ДОБАВЛЕНИЕ НОВЫХ НАБЛЮДЕНИЙ")

    merged, added, replaced = upsert(existing, new)

    logger.info(f"Новых строк добавлено: {added:,}")
    logger.info(f"Существующих строк обновлено (повторная загрузка): {replaced:,}")
    logger.info(f"Размер витрины: {existing.shape} -> {merged.shape}")

    quality_check(merged, mode="update")
    save_dataset(merged)
    save_news_weekly(news_weekly)

    log_load(
        source="retail_weekly",
        operation="update",
        rows=added,
        period_start=start,
        period_end=end,
        message=f"добавлено: {added}, обновлено: {replaced}, всего строк: {len(merged)}",
    )

    return merged


# ============================================================
# ЗАПУСК
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(description="Построение недельной аналитической витрины")

    parser.add_argument("--mode", choices=["initial", "update", "all"], default="all")
    parser.add_argument("--start", help="Начало периода (YYYY-MM-DD)")
    parser.add_argument("--end", help="Конец периода (YYYY-MM-DD)")
    parser.add_argument("--no-news", action="store_true", help="Не подключать новости")
    parser.add_argument("--offline", action="store_true", help="Не обращаться к сети, только локальные файлы")

    return parser.parse_args()


def main():

    args = parse_args()

    ensure_dirs()

    started = time.time()
    use_news = not args.no_news

    try:

        if args.mode in ("initial", "all"):
            run_initial(
                args.start or HISTORY_START,
                args.end or HISTORY_END,
                use_news,
                args.offline,
            )

        if args.mode in ("update", "all"):
            run_update(
                args.start if args.mode == "update" and args.start else UPDATE_START,
                args.end if args.mode == "update" and args.end else UPDATE_END,
                use_news,
                args.offline,
            )

    except Exception as error:

        logger.exception(f"ОШИБКА: {error}")

        log_load(
            source="pipeline",
            operation=args.mode,
            status="error",
            message=error,
        )

        raise

    logger.info("\n" + "#" * 100)
    logger.info(f"ГОТОВО за {time.time() - started:.1f} с")
    logger.info("#" * 100)


if __name__ == "__main__":
    main()

"""
Проверка качества итоговой витрины.
Результат печатается в консоль и сохраняется в data/reports.
"""

import pandas as pd

from config import KEY_COLUMNS, REPORTS_DIR
from load_log import get_logger, section, log_load


logger = get_logger()


def quality_check(df, mode):

    section(logger, "11. ПРОВЕРКА ИТОГОВОЙ ВИТРИНЫ")

    lines = []

    def out(text=""):
        lines.append(str(text))
        logger.info(text)

    out(f"Режим: {mode}")
    out(f"Строк: {len(df):,}")
    out(f"Столбцов: {df.shape[1]}")
    out(f"Период: {df['week_start'].min().date()} — {df['week_end'].max().date()}")
    out(f"Недель: {df['wm_yr_wk'].nunique()}")
    out(f"Категорий: {df['cat_id'].nunique()} {sorted(df['cat_id'].unique())}")
    out(f"Магазинов: {df['store_id'].nunique()} {sorted(df['store_id'].unique())}")
    out(f"Штатов: {df['state_id'].nunique()} {sorted(df['state_id'].unique())}")

    problems = 0

    # --------------------------------------------------------
    # Пропуски
    # --------------------------------------------------------

    out("\nПропуски:")

    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        out("Пропусков нет.")
    else:
        out(missing.to_string())

    # --------------------------------------------------------
    # Дубликаты ключа
    # --------------------------------------------------------

    duplicates = int(df.duplicated(subset=KEY_COLUMNS).sum())

    out(f"\nДубликаты неделя + категория + магазин: {duplicates}")

    if duplicates:
        problems += 1

    # --------------------------------------------------------
    # Отрицательные продажи
    # --------------------------------------------------------

    negative = int((df["sales"] < 0).sum())

    out(f"Отрицательных продаж: {negative}")

    if negative:
        problems += 1

    # --------------------------------------------------------
    # Полнота рядов: у каждой пары категория × магазин
    # должны быть все недели без разрывов
    # --------------------------------------------------------

    all_weeks = df["wm_yr_wk"].nunique()

    series_weeks = df.groupby(["cat_id", "store_id"])["wm_yr_wk"].nunique()

    incomplete_series = series_weeks[series_weeks != all_weeks]

    out(f"Рядов категория × магазин: {len(series_weeks)}")

    if incomplete_series.empty:
        out("OK: все ряды содержат одинаковое число недель.")
    else:
        problems += 1
        out("ВНИМАНИЕ: ряды с пропущенными неделями:")
        out(incomplete_series.to_string())

    gaps = (
        df[["wm_yr_wk", "week_start"]]
        .drop_duplicates()
        .sort_values("week_start")["week_start"]
        .diff()
        .dt.days
        .dropna()
    )

    if (gaps != 7).any():
        problems += 1
        out("ВНИМАНИЕ: между неделями есть разрывы.")
    else:
        out("OK: недели идут подряд без разрывов.")

    # --------------------------------------------------------
    # CPI: одно значение на месяц
    # --------------------------------------------------------

    if "cpi_food_home" in df.columns:

        cpi_check = df.groupby(["year", "month"])["cpi_food_home"].nunique()

        if (cpi_check > 1).any():
            problems += 1
            out("ВНИМАНИЕ: в некоторых месяцах несколько значений CPI.")
        else:
            out("OK: внутри каждого месяца одно значение CPI.")

    # --------------------------------------------------------
    # Новости: одинаковы для всех рядов внутри недели
    # --------------------------------------------------------

    if "news_total_count" in df.columns:

        news_check = df.groupby("wm_yr_wk")["news_total_count"].nunique()

        if (news_check > 1).any():
            problems += 1
            out("ВНИМАНИЕ: новостные признаки различаются внутри недели.")
        else:
            out("OK: новостные признаки одинаковы внутри недели.")

    # --------------------------------------------------------
    # Описательная статистика по продажам
    # --------------------------------------------------------

    out("\nНедельные продажи по категориям:")
    out(df.groupby("cat_id")["sales"].describe().round(1).to_string())

    out("\nПервые строки:")
    out(df.head(10).to_string(index=False))

    # --------------------------------------------------------
    # Сохранение отчёта
    # --------------------------------------------------------

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_file = REPORTS_DIR / f"quality_report_{mode}.txt"
    report_file.write_text("\n".join(lines), encoding="utf-8")

    missing_file = REPORTS_DIR / f"missing_{mode}.csv"
    (
        pd.DataFrame({
            "missing": df.isna().sum(),
            "missing_percent": (df.isna().mean() * 100).round(3),
        })
        .to_csv(missing_file, encoding="utf-8-sig")
    )

    logger.info(f"\nОтчёт о качестве: {report_file}")

    log_load(
        source="retail_weekly",
        operation=f"quality_check_{mode}",
        status="success" if problems == 0 else "warning",
        rows=len(df),
        message=f"найдено проблем: {problems}",
    )

    return problems

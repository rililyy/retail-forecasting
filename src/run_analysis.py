"""
АНАЛИТИЧЕСКАЯ ЧАСТЬ СИСТЕМЫ

Читает подготовленную витрину data/processed/retail_weekly
и выполняет:
    1. анализ динамики (структура, тренды, штаты, магазины);
    2. анализ сезонности (STL-декомпозиция, сезонные индексы);
    3. поиск аномалий и структурных сдвигов;
    4. оценку влияния факторов (цены, события, SNAP, CPI, новости);
    5. проверку стационарности и автокорреляции.

Результаты:
    data/reports/analytics/analytics_report.html — отчёт с графиками и выводами
    data/reports/analytics/findings.txt          — выводы текстом
    data/reports/analytics/figures/*.png         — графики
    data/reports/analytics/tables/*.csv          — таблицы

Запуск:
    python src/run_analysis.py                  # вся витрина
    python src/run_analysis.py --period history # только история (до 2015)
"""

import argparse
import time

from load_log import get_logger, section, log_load
from analytics.common import setup, load_weekly, ANALYTICS_DIR
from analytics import dynamics, seasonality, anomalies, factors, stationarity, report


logger = get_logger()


STEPS = [
    ("dynamics", "1. ДИНАМИКА ПРОДАЖ", dynamics),
    ("seasonality", "2. СЕЗОННОСТЬ", seasonality),
    ("anomalies", "3. АНОМАЛИИ И СТРУКТУРНЫЕ СДВИГИ", anomalies),
    ("factors", "4. ВЛИЯНИЕ ФАКТОРОВ", factors),
    ("stationarity", "5. СТАЦИОНАРНОСТЬ И АВТОКОРРЕЛЯЦИЯ", stationarity),
]


def run(period="all"):

    started = time.time()

    setup()

    logger.info("\n" + "#" * 100)
    logger.info("АНАЛИТИКА")
    logger.info("#" * 100)

    df = load_weekly(period)

    logger.info(
        f"Витрина: {df.shape}, период {df['week_start'].min().date()} — {df['week_end'].max().date()}"
    )

    results = {}

    for key, title, module in STEPS:

        section(logger, title)

        try:
            results[key] = module.run(df)

            for line in results[key]["findings"]:
                logger.info(f"  • {line}")

        except Exception as error:
            logger.exception(f"Ошибка в блоке {key}: {error}")
            log_load(source="analytics", operation=key, status="error", message=error)
            results[key] = {"tables": {}, "figures": {}, "findings": [f"Блок не выполнен: {error}"]}

    section(logger, "6. ОТЧЁТ")

    path = report.build(df, results, period)

    logger.info(f"HTML-отчёт: {path}")
    logger.info(f"Выводы текстом: {ANALYTICS_DIR / 'findings.txt'}")

    log_load(
        source="analytics",
        operation=f"report_{period}",
        rows=len(df),
        period_start=df["week_start"].min().date(),
        period_end=df["week_end"].max().date(),
        message=f"выполнено за {time.time() - started:.1f} с",
    )

    logger.info(f"\nГОТОВО за {time.time() - started:.1f} с")

    return results


def main():
    parser = argparse.ArgumentParser(description="Аналитика недельных продаж")
    parser.add_argument("--period", choices=["all", "history"], default="all")
    args = parser.parse_args()
    run(args.period)


if __name__ == "__main__":
    main()

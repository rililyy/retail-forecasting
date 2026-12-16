"""
ТОЧКА ВХОДА СИСТЕМЫ

1. Подготовка данных (build_dataset): initial + update.
2. Аналитика (run_analysis): отчёт с графиками и выводами.

Запуск:
    python src/main.py                 # подготовка данных + аналитика
    python src/main.py --skip-build    # только аналитика по готовой витрине
    python src/main.py --offline       # без обращений к сети
"""

import argparse
import sys

import build_dataset
import run_analysis
from config import ensure_dirs


def main():

    parser = argparse.ArgumentParser(description="Прогнозно-аналитическая система: запуск")
    parser.add_argument("--skip-build", action="store_true", help="Не пересобирать витрину")
    parser.add_argument("--no-news", action="store_true", help="Без новостей")
    parser.add_argument("--offline", action="store_true", help="Без обращений к сети")
    parser.add_argument("--period", choices=["all", "history"], default="all", help="Период для аналитики")
    args = parser.parse_args()

    ensure_dirs()

    if not args.skip_build:
        argv = ["build_dataset.py", "--mode", "all"]
        if args.no_news:
            argv.append("--no-news")
        if args.offline:
            argv.append("--offline")
        sys.argv = argv
        build_dataset.main()

    run_analysis.run(args.period)


if __name__ == "__main__":
    main()

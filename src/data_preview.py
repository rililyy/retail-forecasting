"""
Предварительный просмотр исходных данных:
размер, первые строки, типы, пропуски, дубликаты, описательная статистика.
"""

import gc

import pandas as pd

from config import (
    CALENDAR_FILE,
    SALES_FILE,
    PRICES_FILE,
    FRED_FILE,
    NEWS_DIR,
    OUTPUT_CSV,
    REPORTS_DIR,
)


DATASETS = {
    "M5 Calendar": CALENDAR_FILE,
    "M5 Sales": SALES_FILE,
    "M5 Prices": PRICES_FILE,
    "FRED CPI Food at Home": FRED_FILE,
}


def analyze_df(name, df, path=None):

    print("\n" + "-" * 120)
    print(name)

    if path is not None:
        print(f"Путь: {path}")

    rows, cols = df.shape

    print("\nОБЩАЯ ИНФОРМАЦИЯ")
    print(f"Количество строк: {rows:,}")
    print(f"Количество столбцов: {cols:,}")

    print("\nПЕРВЫЕ 10 СТРОК")
    print(df.head(10).to_string())

    print("\nТИПЫ ДАННЫХ")
    print(df.dtypes)

    print("\nПРОПУСКИ")

    missing = pd.DataFrame({
        "missing": df.isna().sum(),
        "missing_percent": df.isna().mean() * 100,
    })

    missing = missing[missing["missing"] > 0].sort_values("missing_percent", ascending=False)

    print("Пропусков нет." if missing.empty else missing)

    print("\nДУБЛИКАТЫ")
    print(f"Количество полностью дублирующихся строк: {df.duplicated().sum():,}")

    print("\nDESCRIBE")
    print(df.describe(include="all").transpose().to_string())


def analyze_file(name, path):

    try:
        df = pd.read_csv(path, low_memory=False)
        analyze_df(name, df, path)
        del df
        gc.collect()

    except Exception as error:
        print(f"\n{name}: ошибка при обработке — {error}")


def analyze_news():

    files = sorted(NEWS_DIR.glob("guardian_*.csv"))

    if not files:
        print("\nНовости ещё не загружены (data/raw/news пуст). Запусти build_dataset.py.")
        return

    news = pd.concat(
        [pd.read_csv(f, keep_default_na=False) for f in files],
        ignore_index=True,
    )

    analyze_df(f"The Guardian API — новости ({len(files)} файлов)", news, NEWS_DIR)

    print("\nСтатей по темам:")
    print(news["topic"].value_counts())

    print("\nТоп-10 разделов:")
    print(news["section"].value_counts().head(10))


if __name__ == "__main__":

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nАНАЛИЗ ИСХОДНЫХ ДАННЫХ")

    for name, path in DATASETS.items():
        analyze_file(name, path)

    analyze_news()

    if OUTPUT_CSV.exists():
        analyze_file("ИТОГОВАЯ ВИТРИНА retail_weekly", OUTPUT_CSV)

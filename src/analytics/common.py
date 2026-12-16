"""
Общие функции аналитики: загрузка витрины, агрегаты, сохранение графиков и таблиц.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_CSV, OUTPUT_PARQUET, REPORTS_DIR, HISTORY_END


ANALYTICS_DIR = REPORTS_DIR / "analytics"
FIGURES_DIR = ANALYTICS_DIR / "figures"
TABLES_DIR = ANALYTICS_DIR / "tables"

CATEGORY_COLORS = {
    "FOODS": "#2a78b8",
    "HOUSEHOLD": "#e07b28",
    "HOBBIES": "#3a9e5a",
}

STATE_COLORS = {
    "CA": "#2a78b8",
    "TX": "#c4453c",
    "WI": "#7a5bb5",
}

CATEGORY_NAMES = {
    "FOODS": "Продукты (FOODS)",
    "HOUSEHOLD": "Товары для дома (HOUSEHOLD)",
    "HOBBIES": "Хобби (HOBBIES)",
}

MONTH_NAMES = [
    "янв", "фев", "мар", "апр", "май", "июн",
    "июл", "авг", "сен", "окт", "ноя", "дек",
]

# Факторы, влияние которых оценивается (если столбец есть в витрине)
FACTOR_LABELS = {
    "avg_price": "Средняя цена",
    "event_days": "Дни событий",
    "snap_days": "Дни SNAP",
    "cpi_food_home": "CPI Food at Home",
    "news_walmart_count": "Новости: Walmart (кол-во)",
    "news_food_prices_count": "Новости: цены на продукты (кол-во)",
    "news_us_consumer_count": "Новости: потребители (кол-во)",
    "news_total_count": "Новости: всего",
    "news_sentiment": "Новости: тональность",
}


def setup():

    for path in [ANALYTICS_DIR, FIGURES_DIR, TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 130,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    })


def load_weekly(period="all"):
    """
    period: all — вся витрина; history — только история (до HISTORY_END).
    """

    if OUTPUT_PARQUET.exists():
        try:
            df = pd.read_parquet(OUTPUT_PARQUET)
        except Exception:
            df = None
    else:
        df = None

    if df is None:
        if not OUTPUT_CSV.exists():
            raise FileNotFoundError(
                "Витрина не найдена. Сначала запусти src/build_dataset.py"
            )
        df = pd.read_csv(OUTPUT_CSV, parse_dates=["week_start", "week_end"])

    for col in ["cat_id", "store_id", "state_id"]:
        df[col] = df[col].astype(str)

    df["week_start"] = pd.to_datetime(df["week_start"])
    df["week_end"] = pd.to_datetime(df["week_end"])

    df["period"] = np.where(
        df["week_start"] <= pd.Timestamp(HISTORY_END), "history", "new"
    )

    if period == "history":
        df = df[df["period"] == "history"].copy()

    return df.sort_values(["cat_id", "store_id", "week_start"]).reset_index(drop=True)


def factor_columns(df):
    return [c for c in FACTOR_LABELS if c in df.columns]


def category_weekly(df):
    """
    Недельный ряд по категории (сумма по всем магазинам) + факторы.
    Цена — средняя по магазинам, остальные факторы одинаковы
    внутри недели (CPI, новости) или усредняются (события, SNAP).
    """

    agg = {"sales": ("sales", "sum")}

    extra = [c for c in df.columns if c.startswith("event_") and c.endswith("_days")]

    for col in dict.fromkeys(factor_columns(df) + extra):
        agg[col] = (col, "mean")

    out = (
        df.groupby(["cat_id", "wm_yr_wk", "week_start"], as_index=False)
        .agg(**agg)
        .sort_values(["cat_id", "week_start"])
        .reset_index(drop=True)
    )

    return out


def category_series(df):
    """
    Широкая таблица: индекс — начало недели, столбцы — категории.
    """

    return (
        df.groupby(["week_start", "cat_id"])["sales"].sum()
        .unstack("cat_id")
        .sort_index()
    )


def save_fig(fig, name):
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_table(df, name, index=False):
    path = TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def fmt_int(x):
    return f"{x:,.0f}".replace(",", " ")


def fmt_pct(x, digits=1, sign=False):
    if pd.isna(x):
        return "—"
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",") + "%"


def fmt_num(x, digits=2):
    if pd.isna(x):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def strength_word(r):
    """Словесная оценка силы связи по модулю коэффициента корреляции."""
    if pd.isna(r):
        return "не оценена"
    r = abs(r)
    if r < 0.1:
        return "практически отсутствует"
    if r < 0.3:
        return "слабая"
    if r < 0.5:
        return "умеренная"
    return "сильная"


def plural(n, one, few, many):
    """Согласование с числом: 1 неделя, 2 недели, 5 недель."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many

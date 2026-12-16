"""
Сезонность: STL-декомпозиция рядов категорий, сезонные индексы по месяцам.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from analytics.common import (
    CATEGORY_COLORS,
    CATEGORY_NAMES,
    MONTH_NAMES,
    category_series,
    save_fig,
    save_table,
    fmt_pct,
    fmt_num,
)


PERIOD = 52  # недель в году


def stl_decompose(series, period=PERIOD, trend=None, seasonal=7, robust=True):
    """
    STL: ряд = тренд + сезонность + остаток.
    robust=True — выбросы (например, Рождество) меньше искажают компоненты.
    trend — окно сглаживания тренда в неделях (нечётное);
    None — значение по умолчанию (очень гладкий тренд, ~2 года).
    """
    s = series.dropna().astype(float)
    res = STL(s, period=period, trend=trend, seasonal=seasonal, robust=robust).fit()
    return pd.DataFrame({
        "observed": s,
        "trend": res.trend,
        "seasonal": res.seasonal,
        "resid": res.resid,
    })


def strength(dec):
    """
    Сила тренда и сезонности (Hyndman & Athanasopoulos):
    0 — компонента не выражена, 1 — очень сильная.
    """
    r = dec["resid"].var()
    f_trend = max(0.0, 1 - r / (dec["trend"] + dec["resid"]).var())
    f_season = max(0.0, 1 - r / (dec["seasonal"] + dec["resid"]).var())
    return f_trend, f_season


def run(df):

    result = {"tables": {}, "figures": {}, "findings": [], "decompositions": {}}

    cat = category_series(df)

    if len(cat) < 2 * PERIOD:
        result["findings"].append(
            f"Для оценки годовой сезонности нужно минимум {2 * PERIOD} недель, в витрине {len(cat)} — раздел пропущен."
        )
        return result

    # --------------------------------------------------------
    # STL по каждой категории
    # --------------------------------------------------------

    rows = []

    for c in cat.columns:
        dec = stl_decompose(cat[c])
        result["decompositions"][c] = dec

        f_trend, f_season = strength(dec)

        rows.append({
            "cat_id": c,
            "trend_strength": f_trend,
            "seasonal_strength": f_season,
            "seasonal_amplitude_pct": (dec["seasonal"].max() - dec["seasonal"].min()) / dec["observed"].mean() * 100,
            "resid_std_pct": dec["resid"].std() / dec["observed"].mean() * 100,
        })

        save_table(dec.round(2).reset_index(names="week_start"), f"stl_{c}")

    strength_table = pd.DataFrame(rows).set_index("cat_id")
    result["tables"]["strength"] = strength_table.round(3)
    save_table(strength_table.round(4), "seasonality_strength", index=True)

    # --------------------------------------------------------
    # Сезонный индекс по месяцам:
    # продажи / скользящее среднее за год, чтобы убрать тренд
    # --------------------------------------------------------

    level = cat.rolling(PERIOD, center=True, min_periods=PERIOD // 2).mean()
    ratio = (cat / level)
    ratio["month"] = ratio.index.month

    month_index = ratio.groupby("month").mean() * 100
    month_index.index = [MONTH_NAMES[m - 1] for m in month_index.index]

    result["tables"]["month_index"] = month_index.round(1)
    save_table(month_index.round(2), "seasonality_month_index", index=True)

    # Профиль по неделям года (усреднённая сезонная компонента STL)
    week_profile = pd.DataFrame({
        c: dec["seasonal"].groupby(dec.index.isocalendar().week.values).mean()
        for c, dec in result["decompositions"].items()
    })
    save_table(week_profile.round(2), "seasonality_week_of_year_profile", index=True)

    # --------------------------------------------------------
    # ГРАФИКИ
    # --------------------------------------------------------

    # STL-компоненты
    cats = list(cat.columns)
    fig, axes = plt.subplots(4, len(cats), figsize=(4.4 * len(cats), 8.5), sharex=True)
    axes = np.array(axes).reshape(4, len(cats))
    titles = ["Исходный ряд", "Тренд", "Сезонность", "Остаток"]

    for j, c in enumerate(cats):
        dec = result["decompositions"][c]
        color = CATEGORY_COLORS.get(c, "#555")
        for i, comp in enumerate(["observed", "trend", "seasonal", "resid"]):
            ax = axes[i, j]
            if comp == "resid":
                ax.scatter(dec.index, dec[comp], s=4, color=color)
                ax.axhline(0, color="#888", lw=0.8)
            else:
                ax.plot(dec.index, dec[comp], color=color, lw=1.1)
            if i == 0:
                ax.set_title(c)
            if j == 0:
                ax.set_ylabel(titles[i])
            ax.tick_params(axis="x", labelrotation=45)

    fig.suptitle("STL-декомпозиция недельных продаж (период 52 недели)", fontweight="bold")
    fig.tight_layout()
    result["figures"]["stl"] = save_fig(fig, "05_seasonality_stl")

    # Сезонный индекс по месяцам
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in cats:
        ax.plot(month_index.index, month_index[c], marker="o", lw=2,
                color=CATEGORY_COLORS.get(c), label=CATEGORY_NAMES.get(c, c))
    ax.axhline(100, color="#888", ls="--", lw=1)
    ax.set_ylabel("индекс, среднее за год = 100")
    ax.set_title("Сезонный индекс продаж по месяцам")
    ax.legend()
    fig.tight_layout()
    result["figures"]["month_index"] = save_fig(fig, "06_seasonality_month_index")

    # --------------------------------------------------------
    # ВЫВОДЫ
    # --------------------------------------------------------

    f = result["findings"]

    for c in cats:
        row = strength_table.loc[c]
        mi = month_index[c]
        f.append(
            f"{c}: сила сезонности {fmt_num(row['seasonal_strength'])}, сила тренда {fmt_num(row['trend_strength'])}; "
            f"пиковый месяц — {mi.idxmax()} (индекс {fmt_num(mi.max(), 1)}), "
            f"минимальный — {mi.idxmin()} (индекс {fmt_num(mi.min(), 1)})."
        )

    most = strength_table["seasonal_strength"].idxmax()
    f.append(
        f"Наиболее выраженная годовая сезонность — у категории {most}; "
        f"размах сезонной компоненты {fmt_pct(strength_table.loc[most, 'seasonal_amplitude_pct'])} от среднего уровня. "
        f"Это нужно учитывать в моделях (признаки месяца/недели года или сезонные модели)."
    )

    return result

"""
Аномальные наблюдения и структурные сдвиги.

Аномалия — неделя, остаток STL которой сильно отклоняется от нормы:
робастный z-score = (остаток − медиана) / (1,4826 × MAD), |z| > порога.
MAD (медианное абсолютное отклонение) устойчиво к самим выбросам,
в отличие от обычного стандартного отклонения.

Структурный сдвиг — устойчивое изменение уровня ряда
(например, ремонт или открытие конкурента рядом с магазином):
сравниваются средние продажи за N недель до и после точки.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics.common import (
    CATEGORY_COLORS,
    CATEGORY_NAMES,
    category_series,
    save_fig,
    save_table,
    fmt_pct,
    plural,
)
from analytics.seasonality import stl_decompose, PERIOD


Z_THRESHOLD = 3.5
MIN_DEVIATION_PCT = 5     # отклонение меньше 5% от ожидаемого не считаем аномалией

# Параметры STL для поиска аномалий:
# - тренд гибче, чем по умолчанию (~год вместо ~2 лет), чтобы аномалией
#   считалось резкое недельное отклонение, а не медленное изменение уровня;
# - сезонность сглаживается сильнее и без робастных весов: робастная STL
#   «подгоняет» большинство точек слишком плотно, разброс остатков
#   занижается и обычный шум начинает выглядеть как аномалия.
ANOMALY_STL = {"trend": 53, "seasonal": 13, "robust": False}
SHIFT_WINDOW = 13         # недель до и после (~квартал)
SHIFT_THRESHOLD_PCT = 15  # минимальное изменение уровня
SHIFT_NOISE_RATIO = 5     # и оно должно быть в 5+ раз больше обычного шума ряда


def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        return np.zeros_like(x, dtype=float)
    return (x - med) / (1.4826 * mad)


def is_christmas_week(start, end):
    for year in {start.year, end.year}:
        if start <= pd.Timestamp(year=year, month=12, day=25) <= end:
            return True
    return False


def find_anomalies(series=None, dec=None):
    if dec is None:
        dec = stl_decompose(series, **ANOMALY_STL)
    z = robust_z(dec["resid"].values)
    out = dec.assign(z=z)
    out["expected"] = out["trend"] + out["seasonal"]
    deviation = (out["observed"] / out["expected"].where(out["expected"] > 0) - 1).abs() * 100
    # Статистически необычно И заметно на практике
    return out[(np.abs(out["z"]) > Z_THRESHOLD) & (deviation >= MIN_DEVIATION_PCT)]


def find_level_shift(series, window=SHIFT_WINDOW):
    """
    Самый сильный сдвиг уровня в ряду:
    отношение среднего за window недель после точки к среднему до неё.
    Используются медианы окон — они устойчивы к единичным выбросам.
    """
    s = series.astype(float)
    before = s.rolling(window).median()
    after = s[::-1].rolling(window).median()[::-1].shift(-1)
    change = (after / before - 1) * 100
    change = change.dropna()
    if change.empty:
        return None
    idx = change.abs().idxmax()
    # Шум оценки разницы двух средних по окнам: чем «шумнее» ряд
    # (маленькие продажи), тем больший сдвиг нужен, чтобы считать его реальным
    weekly_noise = (s.pct_change() * 100).replace([np.inf, -np.inf], np.nan).std() / np.sqrt(2)
    noise = weekly_noise * np.sqrt(2 / window)
    return idx, change.loc[idx], before.loc[idx], after.loc[idx], noise


def run(df):

    result = {"tables": {}, "figures": {}, "findings": []}

    week_info = (
        df.groupby("week_start")
        .agg(
            week_end=("week_end", "first"),
            wm_yr_wk=("wm_yr_wk", "first"),
            event_days=("event_days", "max"),
            **({"news_total_count": ("news_total_count", "first")} if "news_total_count" in df.columns else {}),
        )
    )

    # --------------------------------------------------------
    # 1. Аномалии на уровне категорий (вся сеть)
    # --------------------------------------------------------

    cat = category_series(df)
    cat_anoms = []

    if len(cat) >= 2 * PERIOD:
        for c in cat.columns:
            a = find_anomalies(cat[c])
            a = a.assign(cat_id=c)
            cat_anoms.append(a)

    cat_anoms = (
        pd.concat(cat_anoms).reset_index(names="week_start")
        if cat_anoms else pd.DataFrame()
    )

    # --------------------------------------------------------
    # 2. Аномалии по рядам категория × магазин
    # --------------------------------------------------------

    series_anoms = []
    shifts = []

    for (c, store), g in df.groupby(["cat_id", "store_id"]):

        s = g.set_index("week_start")["sales"].sort_index()

        if len(s) >= 2 * PERIOD:
            dec = stl_decompose(s, **ANOMALY_STL)
            a = find_anomalies(dec=dec).assign(cat_id=c, store_id=store)
            series_anoms.append(a)
            # Сдвиг уровня ищем по ряду без сезонности,
            # чтобы обычный сезонный подъём не принимать за сдвиг
            s_shift = dec["observed"] - dec["seasonal"]
        else:
            s_shift = s

        shift = find_level_shift(s_shift)
        if shift is not None:
            idx, change, before, after, noise = shift
            shifts.append({
                "cat_id": c, "store_id": store, "week_start": idx,
                "level_before": before, "level_after": after, "change_pct": change,
                "noise_pct": noise,
            })

    series_anoms = (
        pd.concat(series_anoms).reset_index(names="week_start")
        if series_anoms else pd.DataFrame()
    )

    # --------------------------------------------------------
    # Контекст аномалий: Рождество, события, новости
    # --------------------------------------------------------

    def add_context(a):
        if a.empty:
            return a
        a = a.merge(week_info, left_on="week_start", right_index=True, how="left")
        a["direction"] = np.where(a["resid"] < 0, "провал", "всплеск")
        a["deviation_pct"] = (a["observed"] / a["expected"] - 1) * 100
        a["christmas_week"] = [
            is_christmas_week(s, e) for s, e in zip(a["week_start"], a["week_end"])
        ]
        return a

    cat_anoms = add_context(cat_anoms)
    series_anoms = add_context(series_anoms)

    cols = [c for c in [
        "week_start", "week_end", "cat_id", "store_id", "direction", "observed", "expected",
        "deviation_pct", "z", "christmas_week", "event_days", "news_total_count",
    ] if c in series_anoms.columns or c in cat_anoms.columns]

    if not cat_anoms.empty:
        cat_anoms = cat_anoms[[c for c in cols if c in cat_anoms.columns]].sort_values("week_start")
        save_table(cat_anoms.round(2), "anomalies_categories")

    if not series_anoms.empty:
        series_anoms = series_anoms[[c for c in cols if c in series_anoms.columns]].sort_values(["week_start", "cat_id", "store_id"])
        save_table(series_anoms.round(2), "anomalies_series")

    shifts = pd.DataFrame(shifts)
    if not shifts.empty:
        shifts = shifts.sort_values("change_pct", key=np.abs, ascending=False)
        significant_shifts = shifts[
            (shifts["change_pct"].abs() >= SHIFT_THRESHOLD_PCT)
            & (shifts["change_pct"].abs() >= SHIFT_NOISE_RATIO * shifts["noise_pct"])
        ]
        save_table(shifts.round(2), "level_shifts_all_series")
    else:
        significant_shifts = shifts

    result["tables"]["category_anomalies"] = cat_anoms
    result["tables"]["series_anomalies"] = series_anoms
    result["tables"]["level_shifts"] = significant_shifts

    # --------------------------------------------------------
    # ГРАФИКИ
    # --------------------------------------------------------

    fig, axes = plt.subplots(len(cat.columns), 1, figsize=(12, 2.7 * len(cat.columns)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, c in zip(axes, cat.columns):
        color = CATEGORY_COLORS.get(c, "#555")
        ax.plot(cat.index, cat[c], color=color, lw=1)
        if not cat_anoms.empty:
            a = cat_anoms[cat_anoms["cat_id"] == c]
            ax.scatter(a["week_start"], a["observed"], color="#d62728", s=40, zorder=3, label="аномалия")
            ax.plot(a["week_start"], a["expected"], "x", color="#555", ms=6, label="ожидаемое (тренд + сезон)")
        ax.set_title(CATEGORY_NAMES.get(c, c))
        ax.set_ylabel("ед. в неделю")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Аномальные недели (|robust z| > {Z_THRESHOLD} и отклонение ≥ {MIN_DEVIATION_PCT}%)", fontweight="bold")
    fig.tight_layout()
    result["figures"]["category_anomalies"] = save_fig(fig, "07_anomalies_categories")

    if not significant_shifts.empty:
        top = significant_shifts.head(4)
        fig, axes = plt.subplots(len(top), 1, figsize=(12, 2.5 * len(top)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, (_, r) in zip(axes, top.iterrows()):
            g = df[(df["cat_id"] == r["cat_id"]) & (df["store_id"] == r["store_id"])].set_index("week_start")["sales"]
            ax.plot(g.index, g, color=CATEGORY_COLORS.get(r["cat_id"], "#555"), lw=1)
            ax.axvline(r["week_start"], color="#d62728", ls="--")
            ax.set_title(f"{r['cat_id']} · {r['store_id']}: сдвиг уровня {fmt_pct(r['change_pct'], sign=True)} "
                         f"с {r['week_start']:%d.%m.%Y}")
        fig.tight_layout()
        result["figures"]["level_shifts"] = save_fig(fig, "08_anomalies_level_shifts")

    # --------------------------------------------------------
    # ВЫВОДЫ
    # --------------------------------------------------------

    f = result["findings"]

    if not cat_anoms.empty:
        n = len(cat_anoms)
        xmas = int(cat_anoms["christmas_week"].sum())
        drops = int((cat_anoms["direction"] == "провал").sum())
        f.append(
            f"На уровне категорий найдено {n} {plural(n, 'аномальная неделя', 'аномальные недели', 'аномальных недель')} "
            f"(провалов: {drops}, всплесков: {n - drops}); на неделю Рождества приходится {xmas}."
        )
        if xmas:
            f.append(
                "Провалы в неделю Рождества объясняются закрытием магазинов 25 декабря — "
                "это регулярный календарный эффект, его нужно передавать модели признаком, а не удалять."
            )
    else:
        f.append("Аномальных недель на уровне категорий не найдено.")

    f.append(
        "Регулярно повторяющиеся каждый год эффекты (например, провал в неделю Рождества) входят "
        "в сезонную компоненту и аномалиями не считаются: аномалия — это нетипичное отклонение от "
        "ожидаемого уровня «тренд + сезонность»."
    )

    if not series_anoms.empty:
        by_store = series_anoms.groupby("store_id").size().sort_values(ascending=False)
        f.append(
            f"В рядах «категория × магазин» найдено {len(series_anoms)} "
            f"{plural(len(series_anoms), 'аномальное наблюдение', 'аномальных наблюдения', 'аномальных наблюдений')}; "
            f"больше всего у магазина {by_store.index[0]} ({by_store.iloc[0]})."
        )

    if not significant_shifts.empty:
        stores = ", ".join(sorted(significant_shifts["store_id"].unique()))
        f.append(f"Устойчивые сдвиги уровня продаж найдены в {len(significant_shifts)} рядах (магазины: {stores}).")
        for _, r in significant_shifts.head(4).iterrows():
            f.append(
                f"Структурный сдвиг: {r['cat_id']} в {r['store_id']} — уровень продаж изменился на "
                f"{fmt_pct(r['change_pct'], sign=True)} около {r['week_start']:%d.%m.%Y}. "
                f"При обучении моделей такие ряды стоит проверять отдельно."
            )
    else:
        f.append(f"Устойчивых сдвигов уровня более чем на {SHIFT_THRESHOLD_PCT}% не обнаружено.")

    return result

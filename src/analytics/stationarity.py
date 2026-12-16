"""
Стационарность и автокорреляция рядов категорий —
подготовка к выбору прогнозных моделей.

ADF:  H0 — ряд НЕстационарен (есть единичный корень). p < 0,05 → стационарен.
KPSS: H0 — ряд стационарен.                           p < 0,05 → НЕстационарен.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, acf

from analytics.common import CATEGORY_COLORS, category_series, save_fig, save_table, fmt_num


ALPHA = 0.05
ACF_LAGS = 60


def tests(series):
    s = series.dropna()
    adf_p = adfuller(s, autolag="AIC")[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_p = kpss(s, regression="c", nlags="auto")[1]
    return adf_p, kpss_p


def verdict(adf_p, kpss_p):
    if adf_p < ALPHA and kpss_p >= ALPHA:
        return "стационарен"
    if adf_p >= ALPHA and kpss_p < ALPHA:
        return "нестационарен"
    return "неоднозначно"


def run(df):

    result = {"tables": {}, "figures": {}, "findings": []}

    cat = category_series(df)
    rows = []

    for c in cat.columns:
        s = cat[c].astype(float)
        variants = {
            "уровень": s,
            "первая разность": s.diff(),
            "сезонная разность (52)": s.diff(52),
        }
        for name, v in variants.items():
            if v.dropna().shape[0] < 30:
                continue
            adf_p, kpss_p = tests(v)
            rows.append({
                "cat_id": c, "series": name,
                "adf_p": adf_p, "kpss_p": kpss_p,
                "verdict": verdict(adf_p, kpss_p),
            })

    table = pd.DataFrame(rows)
    result["tables"]["tests"] = table
    save_table(table.round(4), "stationarity_tests")

    # Автокорреляция
    acf_rows = {}
    fig, axes = plt.subplots(len(cat.columns), 1, figsize=(12, 2.4 * len(cat.columns)), sharex=True)
    axes = np.atleast_1d(axes)
    bound = 1.96 / np.sqrt(len(cat))

    for ax, c in zip(axes, cat.columns):
        values = acf(cat[c].dropna(), nlags=min(ACF_LAGS, len(cat) - 2))
        acf_rows[c] = values
        ax.bar(range(len(values)), values, color=CATEGORY_COLORS.get(c, "#555"), width=0.7)
        ax.axhspan(-bound, bound, color="#999", alpha=0.2)
        for lag in (52,):
            if lag < len(values):
                ax.axvline(lag, color="#d62728", ls="--", lw=1)
        ax.set_title(f"{c}: автокорреляционная функция")
        ax.set_ylabel("ACF")
    axes[-1].set_xlabel("лаг, недель (пунктир — 52 недели)")
    fig.tight_layout()
    result["figures"]["acf"] = save_fig(fig, "13_stationarity_acf")

    acf_table = pd.DataFrame(acf_rows)
    acf_table.index.name = "lag"
    save_table(acf_table.round(4), "stationarity_acf", index=True)

    # Выводы
    f = result["findings"]
    for c in cat.columns:
        t = table[table["cat_id"] == c].set_index("series")
        lvl = t.loc["уровень"]
        dif = t.loc["первая разность"] if "первая разность" in t.index else None
        msg = (f"{c}: ряд в уровнях — {lvl['verdict']} (ADF p = {fmt_num(lvl['adf_p'], 3)}, "
               f"KPSS p = {fmt_num(lvl['kpss_p'], 3)})")
        if dif is not None:
            msg += f"; после первой разности — {dif['verdict']}"
        a = acf_table[c]
        msg += f". Автокорреляция на лаге 1: {fmt_num(a.iloc[1])}"
        if len(a) > 52:
            msg += f", на лаге 52: {fmt_num(a.iloc[52])}"
        f.append(msg + ".")

    f.append(
        "Высокая автокорреляция на ближних лагах обосновывает использование лаговых признаков "
        "(продажи 1–4 недели назад) и скользящих средних в прогнозных моделях; "
        "нестационарность по уровню — необходимость учитывать тренд (разности для ARIMA/SARIMA)."
    )

    return result

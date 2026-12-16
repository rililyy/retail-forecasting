"""
Взаимосвязь продаж с факторами:
цены, календарные события, SNAP, CPI, новости.

Важно: и продажи, и CPI растут во времени, поэтому корреляция уровней
может быть ложной (общий тренд). Поэтому связь оценивается дважды:
по уровням и по недельным изменениям (первые разности) — второе
показывает, двигаются ли показатели вместе от недели к неделе.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from analytics.common import (
    CATEGORY_COLORS,
    CATEGORY_NAMES,
    FACTOR_LABELS,
    category_weekly,
    factor_columns,
    save_fig,
    save_table,
    fmt_pct,
    fmt_num,
    strength_word,
)


ALPHA = 0.05
MAX_LAG = 4
EVENT_TYPES = {
    "event_national_days": "Национальные",
    "event_religious_days": "Религиозные",
    "event_cultural_days": "Культурные",
    "event_sporting_days": "Спортивные",
}


def spearman(x, y):
    mask = x.notna() & y.notna()
    if mask.sum() < 10 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
        return np.nan, np.nan
    r, p = stats.spearmanr(x[mask], y[mask])
    return r, p


def detrended(series, window=13):
    """Продажи относительно своего скользящего уровня (1 = обычная неделя)."""
    level = series.rolling(window, center=True, min_periods=window // 2).median()
    return series / level


# ============================================================
# 1. КОРРЕЛЯЦИИ
# ============================================================

def correlations(cw, factors):

    rows = []

    for c, g in cw.groupby("cat_id"):

        g = g.sort_values("week_start")
        sales = g["sales"]
        d_sales = np.log(sales.clip(lower=1)).diff()

        for f in factors:

            r_lvl, p_lvl = spearman(sales, g[f])
            r_dif, p_dif = spearman(d_sales, g[f].diff())

            rows.append({
                "cat_id": c,
                "factor": f,
                "factor_label": FACTOR_LABELS[f],
                "r_level": r_lvl,
                "p_level": p_lvl,
                "r_diff": r_dif,
                "p_diff": p_dif,
            })

    return pd.DataFrame(rows)


def lagged_correlations(cw, factors):
    """
    Связь изменения продаж с изменением фактора k недель назад.
    Нужна, чтобы понять, есть ли запаздывающий эффект (CPI, новости).
    """

    rows = []

    for c, g in cw.groupby("cat_id"):
        g = g.sort_values("week_start")
        d_sales = np.log(g["sales"].clip(lower=1)).diff()

        for f in factors:
            for lag in range(0, MAX_LAG + 1):
                r, p = spearman(d_sales, g[f].diff().shift(lag))
                rows.append({"cat_id": c, "factor": f, "lag_weeks": lag, "r": r, "p": p})

    return pd.DataFrame(rows)


# ============================================================
# 2. КАЛЕНДАРНЫЕ СОБЫТИЯ
# ============================================================

def event_effects(cw):

    rows = []

    for c, g in cw.groupby("cat_id"):
        g = g.sort_values("week_start").copy()
        g["ratio"] = detrended(g["sales"])

        types = {"event_days": "Любое событие"}
        types.update({k: v for k, v in EVENT_TYPES.items() if k in g.columns})

        for col, label in types.items():
            with_event = g.loc[g[col] > 0, "ratio"].dropna()
            without = g.loc[g[col] == 0, "ratio"].dropna()

            if len(with_event) < 3 or len(without) < 3:
                continue

            _, p = stats.mannwhitneyu(with_event, without)

            rows.append({
                "cat_id": c,
                "event_type": label,
                "weeks_with_event": len(with_event),
                "effect_pct": (with_event.mean() / without.mean() - 1) * 100,
                "p_value": p,
            })

    return pd.DataFrame(rows)


# ============================================================
# 3. SNAP (зависит от штата, поэтому на уровне магазина)
# ============================================================

def snap_effects(df):

    rows = []

    for c, g in df.groupby("cat_id"):

        parts = []
        for _, s in g.groupby("store_id"):
            s = s.sort_values("week_start")
            parts.append(pd.DataFrame({"ratio": detrended(s["sales"]).values, "snap_days": s["snap_days"].values}))
        d = pd.concat(parts).dropna()

        r, p = spearman(d["ratio"], d["snap_days"])

        high = d.loc[d["snap_days"] >= 5, "ratio"]
        none = d.loc[d["snap_days"] == 0, "ratio"]

        effect = (high.mean() / none.mean() - 1) * 100 if len(high) and len(none) else np.nan

        rows.append({
            "cat_id": c,
            "r_snap_days": r,
            "p_value": p,
            "effect_5plus_vs_0_pct": effect,
            "weeks_snap_5plus": len(high),
            "weeks_snap_0": len(none),
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. ЦЕНОВАЯ ЭЛАСТИЧНОСТЬ
# ============================================================

def price_elasticity(df):
    """
    log(продажи) = b · log(средняя цена) + эффекты магазина, года и месяца.
    b — эластичность: на сколько % меняются продажи при росте цены на 1%.
    """

    rows = []

    for c, g in df.groupby("cat_id"):

        g = g[(g["sales"] > 0) & (g["avg_price"] > 0)].copy()

        if len(g) < 50:
            continue

        g["log_sales"] = np.log(g["sales"])
        g["log_price"] = np.log(g["avg_price"])

        formula = "log_sales ~ log_price + C(store_id) + C(year) + C(month)"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.ols(formula, data=g).fit(cov_type="HC1")

        ci = model.conf_int().loc["log_price"]

        rows.append({
            "cat_id": c,
            "elasticity": model.params["log_price"],
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": model.pvalues["log_price"],
            "r2": model.rsquared,
            "n": int(model.nobs),
        })

    return pd.DataFrame(rows)


# ============================================================
# ЗАПУСК
# ============================================================

def run(df):

    result = {"tables": {}, "figures": {}, "findings": []}

    factors = factor_columns(df)
    cw = category_weekly(df)

    corr = correlations(cw, factors)
    lags = lagged_correlations(cw, [f for f in factors if f.startswith(("cpi", "news"))])
    events = event_effects(cw)
    snap = snap_effects(df) if "snap_days" in df.columns else pd.DataFrame()
    elast = price_elasticity(df) if "avg_price" in df.columns else pd.DataFrame()

    for name, table in [
        ("factors_correlations", corr),
        ("factors_lagged_correlations", lags),
        ("factors_events", events),
        ("factors_snap", snap),
        ("factors_price_elasticity", elast),
    ]:
        if not table.empty:
            save_table(table.round(4), name)

    result["tables"].update({
        "correlations": corr,
        "lags": lags,
        "events": events,
        "snap": snap,
        "elasticity": elast,
    })

    cats = sorted(cw["cat_id"].unique())

    # --------------------------------------------------------
    # ГРАФИКИ
    # --------------------------------------------------------

    # Тепловая карта корреляций: уровни и изменения
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(factors) + 2), sharey=True)

    for ax, col, pcol, title in [
        (axes[0], "r_level", "p_level", "По уровням"),
        (axes[1], "r_diff", "p_diff", "По недельным изменениям"),
    ]:
        mat = corr.pivot(index="factor_label", columns="cat_id", values=col).reindex(
            [FACTOR_LABELS[f] for f in factors])[cats]
        pmat = corr.pivot(index="factor_label", columns="cat_id", values=pcol).reindex(
            [FACTOR_LABELS[f] for f in factors])[cats]

        im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cats)), cats)
        ax.set_yticks(range(len(mat)), mat.index)
        ax.grid(False)
        ax.set_title(title)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v, p = mat.values[i, j], pmat.values[i, j]
                if pd.notna(v):
                    star = "*" if p < ALPHA else ""
                    ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=8,
                            color="white" if abs(v) > 0.6 else "black")

    fig.colorbar(im, ax=axes, shrink=0.8, label="корреляция Спирмена")
    fig.suptitle("Связь продаж с факторами (* — значимо при α = 0,05)", fontweight="bold")
    result["figures"]["correlations"] = save_fig(fig, "09_factors_correlations")

    # Эффект событий
    if not events.empty:
        pivot = events.pivot(index="event_type", columns="cat_id", values="effect_pct")[cats]
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(pivot))
        w = 0.8 / len(cats)
        for k, c in enumerate(cats):
            ax.bar(x + k * w - 0.4 + w / 2, pivot[c], w, color=CATEGORY_COLORS.get(c), label=c)
        ax.axhline(0, color="#555", lw=0.8)
        ax.set_xticks(x, pivot.index)
        ax.set_ylabel("% к обычной неделе")
        ax.set_title("Продажи в недели с событиями относительно обычного уровня")
        ax.legend()
        fig.tight_layout()
        result["figures"]["events"] = save_fig(fig, "10_factors_events")

    # CPI и продажи FOODS
    if "cpi_food_home" in cw.columns:
        g = cw[cw["cat_id"] == "FOODS"] if "FOODS" in cats else cw[cw["cat_id"] == cats[0]]
        fig, ax1 = plt.subplots(figsize=(12, 3.8))
        ax1.plot(g["week_start"], g["sales"].rolling(13, center=True).mean(),
                 color=CATEGORY_COLORS.get("FOODS"), lw=2, label="Продажи FOODS (ср. 13 нед.)")
        ax1.set_ylabel("ед. в неделю")
        ax2 = ax1.twinx()
        ax2.plot(g["week_start"], g["cpi_food_home"], color="#c4453c", lw=2, label="CPI Food at Home")
        ax2.set_ylabel("CPI")
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
        ax1.set_title("Продажи продуктов и индекс цен на продукты (FRED)")
        fig.tight_layout()
        result["figures"]["cpi"] = save_fig(fig, "11_factors_cpi_foods")

    # Новости и продажи
    if "news_total_count" in cw.columns:
        total = cw.groupby("week_start").agg(sales=("sales", "sum"), news=("news_total_count", "first"))
        fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
        axes[0].plot(total.index, detrended(total["sales"]), color="#333", lw=1)
        axes[0].axhline(1, color="#888", ls="--", lw=0.8)
        axes[0].set_ylabel("продажи / уровень")
        axes[0].set_title("Продажи сети относительно скользящего уровня")
        axes[1].bar(total.index, total["news"], width=6, color="#7a5bb5", alpha=0.7)
        axes[1].set_ylabel("статей в неделю")
        axes[1].set_title("Новостной фон (The Guardian): число статей по темам")
        fig.tight_layout()
        result["figures"]["news"] = save_fig(fig, "12_factors_news")

    # --------------------------------------------------------
    # ВЫВОДЫ
    # --------------------------------------------------------

    f = result["findings"]

    if not elast.empty:
        for _, r in elast.iterrows():
            sig = "значима" if r["p_value"] < ALPHA else "статистически не значима"
            f.append(
                f"Ценовая эластичность {r['cat_id']}: {fmt_num(r['elasticity'])} "
                f"(95% ДИ {fmt_num(r['ci_low'])} … {fmt_num(r['ci_high'])}), {sig}. "
                + ("Рост средней цены на 1% связан с изменением продаж примерно на "
                   f"{fmt_num(r['elasticity'])}%." if r["p_value"] < ALPHA else "")
            )

    if not events.empty:
        any_ev = events[events["event_type"] == "Любое событие"]
        for _, r in any_ev.iterrows():
            sig = "значимо" if r["p_value"] < ALPHA else "не значимо"
            f.append(
                f"{r['cat_id']}: в недели с событиями продажи в среднем {fmt_pct(r['effect_pct'], sign=True)} "
                f"к обычному уровню ({sig}, p = {fmt_num(r['p_value'], 3)})."
            )

    if not snap.empty:
        for _, r in snap.iterrows():
            sig = "статистически значима" if r["p_value"] < ALPHA else "статистически не значима"
            f.append(
                f"SNAP, {r['cat_id']}: недели с 5+ днями SNAP — {fmt_pct(r['effect_5plus_vs_0_pct'], sign=True)} "
                f"к неделям без SNAP; связь с числом дней SNAP {strength_word(r['r_snap_days'])} "
                f"(r = {fmt_num(r['r_snap_days'])}), {sig}."
            )

    # Ложные корреляции по уровням
    spurious = corr[(corr["p_level"] < ALPHA) & (corr["r_level"].abs() >= 0.3) & (corr["p_diff"] >= ALPHA)]
    for _, r in spurious.iterrows():
        f.append(
            f"{r['factor_label']} и {r['cat_id']}: заметная корреляция уровней (r = {fmt_num(r['r_level'])}), "
            f"но по недельным изменениям связи нет — вероятно, это общий тренд, а не влияние фактора."
        )

    news_cols = [x for x in factors if x.startswith("news")]
    if news_cols:
        sig_news = corr[corr["factor"].isin(news_cols) & (corr["p_diff"] < ALPHA)]
        if sig_news.empty:
            f.append(
                "Новостные признаки не показали значимой связи с недельными изменениями продаж; "
                "их полезность для прогноза будет проверена на этапе моделирования."
            )
        else:
            best = sig_news.loc[sig_news["r_diff"].abs().idxmax()]
            f.append(
                f"Наиболее заметная связь среди новостных признаков: {best['factor_label']} — "
                f"{best['cat_id']} (r по изменениям = {fmt_num(best['r_diff'])}, связь {strength_word(best['r_diff'])}). "
                f"Полезность новостей для прогноза будет проверена на этапе моделирования."
            )

    return result

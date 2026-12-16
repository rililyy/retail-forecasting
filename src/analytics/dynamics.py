"""
Динамика продаж: структура, тренды, разрезы по штатам и магазинам.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import HISTORY_END
from analytics.common import (
    CATEGORY_COLORS,
    CATEGORY_NAMES,
    STATE_COLORS,
    category_series,
    save_fig,
    save_table,
    fmt_int,
    fmt_pct,
)


ROLLING_WEEKS = 13  # ~ квартал


def full_years(df, min_weeks=50):
    """
    Годы, в которых есть почти все недели — только их честно сравнивать.
    """
    weeks_per_year = df.groupby("year")["wm_yr_wk"].nunique()
    return sorted(weeks_per_year[weeks_per_year >= min_weeks].index.tolist())


def linear_trend(series):
    """
    Наклон линейного тренда: единиц в год и % от среднего уровня в год.
    """
    s = series.dropna()
    t = (s.index - s.index[0]).days / 365.25
    slope, intercept = np.polyfit(t, s.values, 1)
    return slope, slope / s.mean() * 100


def _boundary(ax, df):
    if (df["period"] == "new").any():
        ax.axvline(pd.Timestamp(HISTORY_END), color="#888", ls="--", lw=1)


def run(df):

    result = {"tables": {}, "figures": {}, "findings": []}

    cat = category_series(df)
    years = full_years(df)

    # --------------------------------------------------------
    # Структура продаж по категориям
    # --------------------------------------------------------

    structure = pd.DataFrame({
        "total_sales": cat.sum(),
        "share_pct": cat.sum() / cat.sum().sum() * 100,
        "mean_weekly": cat.mean(),
        "std_weekly": cat.std(),
        "min_weekly": cat.min(),
        "max_weekly": cat.max(),
    })
    structure["cv_pct"] = structure["std_weekly"] / structure["mean_weekly"] * 100

    trend_rows = []
    for c in cat.columns:
        slope, slope_pct = linear_trend(cat[c])
        trend_rows.append({"cat_id": c, "trend_units_per_year": slope, "trend_pct_per_year": slope_pct})

    trend = pd.DataFrame(trend_rows).set_index("cat_id")
    structure = structure.join(trend).sort_values("total_sales", ascending=False)

    result["tables"]["structure"] = structure.round(2)
    save_table(structure.round(3), "dynamics_category_structure", index=True)

    # --------------------------------------------------------
    # Средние недельные продажи по годам (а не суммы — годы неполные)
    # --------------------------------------------------------

    yearly = (
        df.groupby(["year", "wm_yr_wk", "cat_id"])["sales"].sum()
        .groupby(["year", "cat_id"]).mean()
        .unstack("cat_id")
    )
    yearly["TOTAL"] = yearly.sum(axis=1)

    yearly_growth = yearly.pct_change() * 100

    result["tables"]["yearly"] = yearly.round(0)
    result["tables"]["yearly_growth"] = yearly_growth.round(2)
    save_table(yearly.round(1), "dynamics_yearly_mean_weekly", index=True)
    save_table(yearly_growth.round(2), "dynamics_yearly_growth_pct", index=True)

    # --------------------------------------------------------
    # Штаты
    # --------------------------------------------------------

    state_week = df.groupby(["week_start", "state_id"])["sales"].sum().unstack("state_id")

    state_table = pd.DataFrame({
        "share_pct": state_week.sum() / state_week.sum().sum() * 100,
        "mean_weekly": state_week.mean(),
        "stores": df.groupby("state_id")["store_id"].nunique(),
    })

    state_cat = (
        df.groupby(["state_id", "cat_id"])["sales"].sum()
        .unstack("cat_id")
    )
    state_cat = state_cat.div(state_cat.sum(axis=1), axis=0) * 100
    state_table = state_table.join(state_cat.add_prefix("share_in_state_"))

    if len(years) >= 2:
        y0, y1 = years[0], years[-1]
        st_year = df.groupby(["state_id", "year", "wm_yr_wk"])["sales"].sum().groupby(["state_id", "year"]).mean().unstack("year")
        state_table[f"growth_{y0}_{y1}_pct"] = (st_year[y1] / st_year[y0] - 1) * 100

    result["tables"]["states"] = state_table.round(2)
    save_table(state_table.round(3), "dynamics_states", index=True)

    # --------------------------------------------------------
    # Магазины
    # --------------------------------------------------------

    store_year = (
        df.groupby(["store_id", "year", "wm_yr_wk"])["sales"].sum()
        .groupby(["store_id", "year"]).mean()
        .unstack("year")
    )

    store_table = pd.DataFrame({
        "state_id": df.groupby("store_id")["state_id"].first(),
        "mean_weekly": df.groupby(["store_id", "wm_yr_wk"])["sales"].sum().groupby("store_id").mean(),
    })
    store_table["share_pct"] = (
        df.groupby("store_id")["sales"].sum() / df["sales"].sum() * 100
    )

    if len(years) >= 2:
        store_table[f"growth_{y0}_{y1}_pct"] = (store_year[y1] / store_year[y0] - 1) * 100

    store_table = store_table.sort_values("mean_weekly", ascending=False)

    result["tables"]["stores"] = store_table.round(2)
    save_table(store_table.round(3), "dynamics_stores", index=True)
    save_table(store_year.round(1), "dynamics_store_year_mean_weekly", index=True)

    # --------------------------------------------------------
    # ГРАФИКИ
    # --------------------------------------------------------

    # 1. Недельные продажи по категориям + скользящее среднее
    fig, axes = plt.subplots(len(cat.columns), 1, figsize=(12, 2.8 * len(cat.columns)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, c in zip(axes, structure.index):
        color = CATEGORY_COLORS.get(c, "#555")
        ax.plot(cat.index, cat[c], color=color, lw=0.9, alpha=0.55, label="Недельные продажи")
        ax.plot(cat.index, cat[c].rolling(ROLLING_WEEKS, center=True).mean(), color=color, lw=2.2,
                label=f"Скользящее среднее {ROLLING_WEEKS} нед.")
        ax.set_title(CATEGORY_NAMES.get(c, c))
        ax.set_ylabel("ед. в неделю")
        _boundary(ax, df)

    axes[0].legend(loc="upper left")
    fig.suptitle("Динамика недельных продаж по категориям", fontweight="bold", y=1.0)
    fig.tight_layout()
    result["figures"]["categories"] = save_fig(fig, "01_dynamics_categories")

    # 2. Штаты
    fig, ax = plt.subplots(figsize=(12, 4))
    for s in state_week.columns:
        color = STATE_COLORS.get(s, None)
        ax.plot(state_week.index, state_week[s], color=color, lw=0.7, alpha=0.35)
        ax.plot(state_week.index, state_week[s].rolling(ROLLING_WEEKS, center=True).mean(),
                color=color, lw=2.2, label=s)
    _boundary(ax, df)
    ax.set_title("Недельные продажи по штатам (линия — скользящее среднее 13 нед.)")
    ax.set_ylabel("ед. в неделю")
    ax.legend(ncol=3)
    fig.tight_layout()
    result["figures"]["states"] = save_fig(fig, "02_dynamics_states")

    # 3. Магазины: индекс к первому полному году
    if len(years) >= 2:
        base = store_year[years[0]]
        index = store_year[years].div(base, axis=0) * 100
        index = index.loc[store_table.index]

        fig, ax = plt.subplots(figsize=(1.2 * len(years) + 3, 0.45 * len(index) + 1.5))
        vmax = max(abs(index.values - 100).max(), 5)
        im = ax.imshow(index.values - 100, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(years)), [str(y) for y in years])
        ax.set_yticks(range(len(index)), index.index)
        for i in range(index.shape[0]):
            for j in range(index.shape[1]):
                ax.text(j, i, f"{index.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
        ax.grid(False)
        ax.set_title(f"Средние недельные продажи магазинов,\nиндекс к {years[0]} году (= 100)")
        fig.colorbar(im, ax=ax, label="отклонение от базы, п.п.")
        fig.tight_layout()
        result["figures"]["stores"] = save_fig(fig, "03_dynamics_stores_index")

    # 4. Структура категорий по годам
    share_year = yearly.drop(columns="TOTAL")
    share_year = share_year.div(share_year.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(9, 3.8))
    bottom = np.zeros(len(share_year))
    for c in structure.index:
        ax.bar(share_year.index.astype(str), share_year[c], bottom=bottom,
               color=CATEGORY_COLORS.get(c), label=c)
        for x, b, v in zip(range(len(share_year)), bottom, share_year[c]):
            ax.text(x, b + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
        bottom += share_year[c].values
    ax.set_ylabel("% продаж")
    ax.set_title("Доли категорий в продажах по годам")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(False)
    fig.tight_layout()
    result["figures"]["shares"] = save_fig(fig, "04_dynamics_category_shares")

    # --------------------------------------------------------
    # ВЫВОДЫ
    # --------------------------------------------------------

    f = result["findings"]

    top = structure.index[0]
    f.append(
        f"Крупнейшая категория — {top}: {fmt_pct(structure.loc[top, 'share_pct'])} всех проданных единиц, "
        f"в среднем {fmt_int(structure.loc[top, 'mean_weekly'])} ед. в неделю по сети."
    )

    for c in structure.index:
        f.append(
            f"{c}: линейный тренд {fmt_pct(structure.loc[c, 'trend_pct_per_year'], sign=True)} в год "
            f"от среднего уровня, коэффициент вариации недельных продаж {fmt_pct(structure.loc[c, 'cv_pct'])}."
        )

    if len(years) >= 2:
        g = (yearly.loc[y1, "TOTAL"] / yearly.loc[y0, "TOTAL"] - 1) * 100
        f.append(f"Средние недельные продажи сети в {y1} году относительно {y0}: {fmt_pct(g, sign=True)}.")

        col = f"growth_{y0}_{y1}_pct"
        best = store_table[col].idxmax()
        worst = store_table[col].idxmin()
        f.append(
            f"Сильнее всего выросли продажи магазина {best} ({fmt_pct(store_table.loc[best, col], sign=True)}), "
            f"слабее всего — {worst} ({fmt_pct(store_table.loc[worst, col], sign=True)}) за {y0}–{y1}."
        )

    top_state = state_table["share_pct"].idxmax()
    f.append(
        f"Наибольшая доля продаж — штат {top_state} ({fmt_pct(state_table.loc[top_state, 'share_pct'])}, "
        f"магазинов: {int(state_table.loc[top_state, 'stores'])})."
    )

    return result

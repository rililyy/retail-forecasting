"""
Сборка HTML-отчёта по результатам аналитики.
Отчёт самодостаточный: графики встроены в файл, его можно открыть
в браузере или переслать.
"""

import base64
import html
from datetime import datetime

import pandas as pd

from analytics.common import ANALYTICS_DIR, CATEGORY_NAMES, fmt_int


CSS = """
:root { --ink:#1d2433; --muted:#5b6475; --line:#e3e6ec; --bg:#ffffff; --soft:#f5f7fa; --accent:#2a78b8; }
* { box-sizing: border-box; }
body { margin:0; font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 40px 0 12px; padding-bottom: 6px; border-bottom: 2px solid var(--line); }
h3 { font-size: 15px; margin: 22px 0 8px; color: var(--muted); }
.sub { color: var(--muted); margin-bottom: 20px; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 20px 0; }
.kpi { background: var(--soft); border-radius: 10px; padding: 12px 14px; }
.kpi b { display:block; font-size: 20px; }
.kpi span { color: var(--muted); font-size: 13px; }
ul.findings { background: #f0f6fc; border-left: 4px solid var(--accent); padding: 12px 16px 12px 34px; border-radius: 6px; }
ul.findings li { margin: 4px 0; }
img { max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; margin: 8px 0; }
.tbl { overflow-x: auto; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 10px; text-align: right; white-space: nowrap; }
th { background: var(--soft); text-align: center; }
td:first-child, th:first-child { text-align: left; }
nav a { margin-right: 14px; color: var(--accent); text-decoration: none; font-size: 14px; }
footer { color: var(--muted); font-size: 12px; margin-top: 40px; }
"""


def img_tag(path):
    if path is None or not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(path.stem)}">'


def table_html(df, index=True, digits=2, max_rows=40):
    if df is None or len(df) == 0:
        return ""
    df = df.head(max_rows).copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else f"{v:,.{digits}f}".replace(",", " ").replace(".", ","))
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%d.%m.%Y")
    return f'<div class="tbl">{df.to_html(index=index, border=0, escape=True)}</div>'


def findings_html(items):
    if not items:
        return ""
    return "<ul class='findings'>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>"


def build(df, results, period):

    dyn = results["dynamics"]
    sea = results["seasonality"]
    ano = results["anomalies"]
    fac = results["factors"]
    sta = results["stationarity"]

    kpis = [
        (f"{df['week_start'].min():%d.%m.%Y} – {df['week_end'].max():%d.%m.%Y}", "период"),
        (str(df["wm_yr_wk"].nunique()), "недель"),
        (str(df["cat_id"].nunique()), "категории"),
        (str(df["store_id"].nunique()), "магазинов"),
        (str(df["state_id"].nunique()), "штата"),
        (fmt_int(df["sales"].sum()), "продано единиц"),
    ]

    parts = [
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Аналитика продаж</title>",
        f"<style>{CSS}</style></head><body><main>",
        "<h1>Аналитический отчёт: недельные продажи по категориям</h1>",
        f"<div class='sub'>M5 Walmart + FRED CPI + новости The Guardian · "
        f"данные: {'только история' if period == 'history' else 'история и новые данные'} · "
        f"сформирован {datetime.now():%d.%m.%Y %H:%M}</div>",
        "<nav><a href='#dyn'>Динамика</a><a href='#season'>Сезонность</a>"
        "<a href='#anom'>Аномалии</a><a href='#factors'>Факторы</a><a href='#stat'>Стационарность</a></nav>",
        "<div class='kpis'>" + "".join(f"<div class='kpi'><b>{v}</b><span>{l}</span></div>" for v, l in kpis) + "</div>",

        # ---------------- Динамика
        "<h2 id='dyn'>1. Динамика продаж</h2>",
        findings_html(dyn["findings"]),
        img_tag(dyn["figures"].get("categories")),
        "<h3>Структура продаж и тренд по категориям</h3>",
        table_html(dyn["tables"].get("structure", pd.DataFrame()).rename(columns={
            "total_sales": "Всего, ед.", "share_pct": "Доля, %", "mean_weekly": "Ср. в неделю",
            "std_weekly": "Ст. откл.", "min_weekly": "Мин.", "max_weekly": "Макс.", "cv_pct": "Коэф. вар., %",
            "trend_units_per_year": "Тренд, ед./год", "trend_pct_per_year": "Тренд, %/год"})),
        "<h3>Средние недельные продажи по годам</h3>",
        table_html(dyn["tables"].get("yearly"), digits=0),
        img_tag(dyn["figures"].get("shares")),
        img_tag(dyn["figures"].get("states")),
        "<h3>Штаты</h3>",
        table_html(dyn["tables"].get("states")),
        img_tag(dyn["figures"].get("stores")),
        "<h3>Магазины</h3>",
        table_html(dyn["tables"].get("stores")),

        # ---------------- Сезонность
        "<h2 id='season'>2. Сезонность</h2>",
        findings_html(sea["findings"]),
        img_tag(sea["figures"].get("stl")),
        table_html(sea["tables"].get("strength", pd.DataFrame()).rename(columns={
            "trend_strength": "Сила тренда", "seasonal_strength": "Сила сезонности",
            "seasonal_amplitude_pct": "Размах сезонности, %", "resid_std_pct": "Ст. откл. остатка, %"}), digits=3),
        img_tag(sea["figures"].get("month_index")),
        table_html(sea["tables"].get("month_index", pd.DataFrame()).T, digits=1),

        # ---------------- Аномалии
        "<h2 id='anom'>3. Аномальные наблюдения</h2>",
        findings_html(ano["findings"]),
        img_tag(ano["figures"].get("category_anomalies")),
        "<h3>Аномальные недели по категориям</h3>",
        table_html(ano["tables"].get("category_anomalies"), index=False),
        img_tag(ano["figures"].get("level_shifts")),
        "<h3>Структурные сдвиги уровня</h3>",
        table_html(ano["tables"].get("level_shifts"), index=False),

        # ---------------- Факторы
        "<h2 id='factors'>4. Влияние факторов</h2>",
        findings_html(fac["findings"]),
        img_tag(fac["figures"].get("correlations")),
        img_tag(fac["figures"].get("events")),
        "<h3>Эффект календарных событий</h3>",
        table_html(fac["tables"].get("events"), index=False, digits=3),
        "<h3>SNAP</h3>",
        table_html(fac["tables"].get("snap"), index=False, digits=3),
        "<h3>Ценовая эластичность (log-log регрессия с эффектами магазина, года и месяца)</h3>",
        table_html(fac["tables"].get("elasticity"), index=False, digits=3),
        img_tag(fac["figures"].get("cpi")),
        img_tag(fac["figures"].get("news")),

        # ---------------- Стационарность
        "<h2 id='stat'>5. Стационарность и автокорреляция</h2>",
        findings_html(sta["findings"]),
        table_html(sta["tables"].get("tests"), index=False, digits=4),
        img_tag(sta["figures"].get("acf")),

        "<footer>Таблицы с полными результатами — в data/reports/analytics/tables, "
        "графики — в data/reports/analytics/figures.</footer>",
        "</main></body></html>",
    ]

    path = ANALYTICS_DIR / "analytics_report.html"
    path.write_text("\n".join(parts), encoding="utf-8")

    # Текстовая сводка выводов — удобно вставлять в отчёт
    summary = []
    for title, key in [("ДИНАМИКА", "dynamics"), ("СЕЗОННОСТЬ", "seasonality"),
                       ("АНОМАЛИИ", "anomalies"), ("ФАКТОРЫ", "factors"), ("СТАЦИОНАРНОСТЬ", "stationarity")]:
        summary.append(title)
        summary += [f"- {x}" for x in results[key]["findings"]]
        summary.append("")
    (ANALYTICS_DIR / "findings.txt").write_text("\n".join(summary), encoding="utf-8")

    return path

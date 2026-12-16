"""
Обработка новостей: очистка текста, оценка тональности,
агрегация до недель M5.

Признаки на неделю (одинаковы для всех магазинов и категорий):
    news_<тема>_count      — число статей по теме за неделю
    news_<тема>_sentiment  — средняя тональность статей темы (-1 … +1)
    news_total_count       — число уникальных статей по всем темам
    news_sentiment         — средняя тональность всех уникальных статей
"""

import html
import re

import numpy as np
import pandas as pd

from config import NEWS_DIR, NEWS_TOPICS
from load_log import get_logger, section, log_load
from news_api import load_raw_news


logger = get_logger()


TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


# ============================================================
# ОЧИСТКА ТЕКСТА
# ============================================================

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)

    return text.strip()


# ============================================================
# ТОНАЛЬНОСТЬ
# ============================================================

def _get_sentiment_analyzer():

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()

    except ImportError:
        logger.warning(
            "Библиотека vaderSentiment не установлена — тональность не считается. "
            "Установи: pip install vaderSentiment"
        )
        return None


def add_sentiment(news):

    analyzer = _get_sentiment_analyzer()

    if analyzer is None:
        news["sentiment"] = np.nan
        return news

    texts = (news["title"] + ". " + news["trail_text"]).tolist()

    news["sentiment"] = [
        analyzer.polarity_scores(text)["compound"]
        for text in texts
    ]

    return news


# ============================================================
# ПОКРЫТИЕ ПЕРИОДА СЫРЫМИ ФАЙЛАМИ
# ============================================================

def _covered_ranges(topic):
    """
    Из имён файлов guardian_<topic>_<from>_<to>.csv
    получаем интервалы дат, которые реально загружены.
    """

    ranges = []

    for path in NEWS_DIR.glob(f"guardian_{topic}_*.csv"):

        parts = path.stem.rsplit("_", 2)

        try:
            ranges.append((pd.Timestamp(parts[1]), pd.Timestamp(parts[2])))
        except (ValueError, IndexError):
            continue

    return ranges


def _is_covered(week_start, week_end, ranges):
    """
    Неделя считается загруженной, если и её первый, и последний день
    попадают в загруженные интервалы (неделя может стыковать два года).
    """

    def day_covered(day):
        return any(start <= day <= end for start, end in ranges)

    return day_covered(week_start) and day_covered(week_end)


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def build_news_weekly(calendar, weeks, start, end, topics=None):

    section(logger, "9. ОБРАБОТКА НОВОСТЕЙ")

    topics = topics or NEWS_TOPICS

    news = load_raw_news(start, end, topics)

    logger.info(f"Статей в сырых файлах за период: {len(news):,}")

    # --------------------------------------------------------
    # Очистка и дедупликация
    # --------------------------------------------------------

    news["title"] = news["title"].map(clean_text)
    news["trail_text"] = news["trail_text"].map(clean_text)

    before = len(news)
    news = news.drop_duplicates(subset=["topic", "article_id"])
    logger.info(f"Дубликатов статей внутри тем удалено: {before - len(news)}")

    news = news[news["title"] != ""]

    # --------------------------------------------------------
    # Тональность
    # --------------------------------------------------------

    news = add_sentiment(news)

    # --------------------------------------------------------
    # Дата -> неделя M5
    # --------------------------------------------------------

    date_to_week = calendar[["date", "wm_yr_wk"]].drop_duplicates()

    news = news.merge(date_to_week, on="date", how="inner")

    # --------------------------------------------------------
    # Агрегация по темам
    # --------------------------------------------------------

    result = weeks[["wm_yr_wk", "week_start", "week_end"]].copy()

    for topic in topics:

        topic_news = news[news["topic"] == topic]

        agg = (
            topic_news
            .groupby("wm_yr_wk")
            .agg(
                **{
                    f"news_{topic}_count": ("article_id", "count"),
                    f"news_{topic}_sentiment": ("sentiment", "mean"),
                }
            )
            .reset_index()
        )

        result = result.merge(agg, on="wm_yr_wk", how="left")

        # Неделя загружена, но статей нет -> 0 статей, нейтральная тональность.
        # Неделя не загружена вовсе -> пропуск (NaN), чтобы не выдавать нули за данные.
        ranges = _covered_ranges(topic)

        covered = result.apply(
            lambda r: _is_covered(r["week_start"], r["week_end"], ranges),
            axis=1,
        )

        count_col = f"news_{topic}_count"
        sent_col = f"news_{topic}_sentiment"

        result.loc[covered, count_col] = result.loc[covered, count_col].fillna(0)
        result.loc[covered, sent_col] = result.loc[covered, sent_col].fillna(0.0)

        not_covered = int((~covered).sum())

        if not_covered:
            logger.warning(f"[{topic}] недель без загруженных новостей: {not_covered}")

    # --------------------------------------------------------
    # Общие показатели по уникальным статьям
    # --------------------------------------------------------

    unique_news = news.drop_duplicates(subset=["article_id"])

    total = (
        unique_news
        .groupby("wm_yr_wk")
        .agg(
            news_total_count=("article_id", "count"),
            news_sentiment=("sentiment", "mean"),
        )
        .reset_index()
    )

    result = result.merge(total, on="wm_yr_wk", how="left")

    count_cols = [f"news_{t}_count" for t in topics]
    any_covered = result[count_cols].notna().any(axis=1)

    result.loc[any_covered, "news_total_count"] = (
        result.loc[any_covered, "news_total_count"].fillna(0)
    )
    result.loc[any_covered, "news_sentiment"] = (
        result.loc[any_covered, "news_sentiment"].fillna(0.0)
    )

    result = result.drop(columns=["week_start", "week_end"])

    logger.info(f"Недельная таблица новостей: {result.shape}")
    logger.info(
        "Среднее число статей в неделю по темам:\n"
        + result[count_cols + ["news_total_count"]].mean().round(2).to_string()
    )

    log_load(
        source="guardian_news",
        operation="process_weekly",
        rows=len(news),
        period_start=start,
        period_end=end,
        message=f"недель: {len(result)}",
    )

    return result


def merge_news(weekly, news_weekly):

    weekly = weekly.drop(
        columns=[c for c in news_weekly.columns if c != "wm_yr_wk"],
        errors="ignore",
    )

    weekly = weekly.merge(
        news_weekly,
        on="wm_yr_wk",
        how="left",
        validate="many_to_one",
    )

    logger.info(f"Пропусков news_total_count после объединения: {weekly['news_total_count'].isna().sum():,}")

    return weekly

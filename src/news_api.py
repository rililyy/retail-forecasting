"""
Источник 3. Новости — The Guardian Open Platform API.

Документация: https://open-platform.theguardian.com/documentation/
Эндпоинт:     GET https://content.guardianapis.com/search

Для каждой темы из config.NEWS_TOPICS скачиваются все статьи
за период (заголовок, анонс, дата публикации, раздел, ссылка).
Сырые ответы сохраняются в data/raw/news/ — по одному CSV на тему и год,
поэтому повторный запуск не делает лишних запросов к API.
"""

import time

import pandas as pd
import requests

from config import (
    GUARDIAN_API_URL,
    GUARDIAN_API_KEY,
    GUARDIAN_PAGE_SIZE,
    GUARDIAN_PAUSE_SEC,
    GUARDIAN_MAX_RETRIES,
    NEWS_DIR,
    NEWS_TOPICS,
)
from load_log import get_logger, section, log_load


logger = get_logger()


RAW_COLUMNS = [
    "article_id",
    "topic",
    "published_at",
    "title",
    "trail_text",
    "section",
    "url",
]


class GuardianAPIError(Exception):
    pass


# ============================================================
# ЗАПРОС ОДНОЙ СТРАНИЦЫ
# ============================================================

def _request_page(session, query, from_date, to_date, page):

    params = {
        "q": query,
        "from-date": from_date,
        "to-date": to_date,
        "use-date": "published",
        "order-by": "oldest",
        "page-size": GUARDIAN_PAGE_SIZE,
        "page": page,
        "show-fields": "trailText",
        "api-key": GUARDIAN_API_KEY,
    }

    for attempt in range(1, GUARDIAN_MAX_RETRIES + 1):

        try:
            response = session.get(GUARDIAN_API_URL, params=params, timeout=30)

        except requests.RequestException as error:
            wait = 2 ** attempt
            logger.warning(f"Сетевая ошибка ({error}), повтор через {wait} с")
            time.sleep(wait)
            continue

        if response.status_code == 200:

            payload = response.json().get("response", {})

            if payload.get("status") != "ok":
                raise GuardianAPIError(f"Ответ API: {payload}")

            return payload

        if response.status_code in (401, 403):
            raise GuardianAPIError(
                "Неверный или заблокированный API-ключ Guardian. "
                "Получи бесплатный ключ: https://open-platform.theguardian.com/access/ "
                "и укажи его в .env (GUARDIAN_API_KEY=...)."
            )

        if response.status_code == 429 or response.status_code >= 500:
            wait = 2 ** attempt * 2
            logger.warning(
                f"HTTP {response.status_code}, повтор через {wait} с "
                f"(попытка {attempt}/{GUARDIAN_MAX_RETRIES})"
            )
            time.sleep(wait)
            continue

        raise GuardianAPIError(
            f"HTTP {response.status_code}: {response.text[:300]}"
        )

    raise GuardianAPIError(
        f"Не удалось получить страницу {page} после {GUARDIAN_MAX_RETRIES} попыток"
    )


# ============================================================
# ВСЕ СТАТЬИ ПО ЗАПРОСУ ЗА ПЕРИОД
# ============================================================

def fetch_articles(topic, query, from_date, to_date, session=None):

    session = session or requests.Session()

    rows = []
    page = 1
    pages = 1

    while page <= pages:

        payload = _request_page(session, query, from_date, to_date, page)

        pages = int(payload.get("pages", 0) or 0)

        if page == 1:
            logger.info(
                f"  [{topic}] {from_date} — {to_date}: "
                f"найдено {payload.get('total', 0):,} статей, страниц: {pages}"
            )

        for item in payload.get("results", []):

            fields = item.get("fields") or {}

            rows.append({
                "article_id": item.get("id"),
                "topic": topic,
                "published_at": item.get("webPublicationDate"),
                "title": item.get("webTitle", ""),
                "trail_text": fields.get("trailText", ""),
                "section": item.get("sectionName", ""),
                "url": item.get("webUrl", ""),
            })

        page += 1

        time.sleep(GUARDIAN_PAUSE_SEC)

    return pd.DataFrame(rows, columns=RAW_COLUMNS)


# ============================================================
# РАЗБИЕНИЕ ПЕРИОДА ПО ГОДАМ
# ============================================================

def _year_chunks(start, end):

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    chunks = []

    for year in range(start.year, end.year + 1):

        chunk_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        chunk_end = min(end, pd.Timestamp(year=year, month=12, day=31))

        chunks.append((chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))

    return chunks


def raw_file_path(topic, from_date, to_date):
    return NEWS_DIR / f"guardian_{topic}_{from_date}_{to_date}.csv"


# ============================================================
# ЗАГРУЗКА НОВОСТЕЙ ЗА ПЕРИОД
# ============================================================

def download_news(start, end, topics=None, force=False, offline=False):
    """
    Скачивает новости за период [start, end] по всем темам.
    Уже скачанные куски (тема × год) повторно не запрашиваются,
    если не указан force=True.

    Возвращает список путей к сырым файлам.
    """

    section(logger, "8. ЗАГРУЗКА НОВОСТЕЙ (THE GUARDIAN API)")

    topics = topics or NEWS_TOPICS

    NEWS_DIR.mkdir(parents=True, exist_ok=True)

    if GUARDIAN_API_KEY == "test":
        logger.info(
            "Используется демонстрационный ключ 'test'. "
            "Для стабильной работы укажи свой ключ в .env."
        )

    session = requests.Session()
    files = []

    for topic, query in topics.items():

        for from_date, to_date in _year_chunks(start, end):

            path = raw_file_path(topic, from_date, to_date)

            if path.exists() and not force:
                logger.info(f"  [{topic}] {from_date} — {to_date}: уже загружено, пропуск")
                files.append(path)
                continue

            if offline:
                logger.warning(
                    f"  [{topic}] {from_date} — {to_date}: нет локального файла, "
                    f"а режим offline — пропуск"
                )
                continue

            try:
                df = fetch_articles(topic, query, from_date, to_date, session=session)

                df.to_csv(path, index=False, encoding="utf-8")
                files.append(path)

                log_load(
                    source=f"guardian_news:{topic}",
                    operation="download",
                    rows=len(df),
                    period_start=from_date,
                    period_end=to_date,
                    message=f"q={query}",
                )

            except Exception as error:

                logger.error(f"  [{topic}] {from_date} — {to_date}: ошибка — {error}")

                log_load(
                    source=f"guardian_news:{topic}",
                    operation="download",
                    status="error",
                    period_start=from_date,
                    period_end=to_date,
                    message=error,
                )

    return files


def load_raw_news(start, end, topics=None):
    """
    Читает все сырые файлы новостей и оставляет статьи за период.
    """

    topics = topics or NEWS_TOPICS

    frames = []

    for topic in topics:
        for path in sorted(NEWS_DIR.glob(f"guardian_{topic}_*.csv")):
            frames.append(pd.read_csv(path, dtype=str, keep_default_na=False))

    if not frames:
        empty = pd.DataFrame({col: pd.Series(dtype=str) for col in RAW_COLUMNS})
        empty["date"] = pd.Series(dtype="datetime64[ns]")
        return empty

    news = pd.concat(frames, ignore_index=True)

    news["published_at"] = pd.to_datetime(news["published_at"], errors="coerce", utc=True)

    news = news.dropna(subset=["published_at", "article_id"])

    # Дата публикации без часового пояса
    news["date"] = news["published_at"].dt.tz_convert(None).dt.normalize()

    mask = (news["date"] >= pd.Timestamp(start)) & (news["date"] <= pd.Timestamp(end))

    return news.loc[mask].reset_index(drop=True)

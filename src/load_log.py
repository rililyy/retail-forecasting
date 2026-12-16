"""
Журнал загрузок и логирование конвейера.

1. data/logs/load_log.csv — табличный журнал загрузок:
   какой источник, какой период, сколько строк, успех/ошибка.
2. data/logs/pipeline.log — подробный текстовый лог запуска.
"""

import csv
import logging
from datetime import datetime

from config import LOAD_LOG_FILE, PIPELINE_LOG_FILE, LOGS_DIR


RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

LOG_COLUMNS = [
    "timestamp",
    "run_id",
    "source",
    "operation",
    "period_start",
    "period_end",
    "rows",
    "status",
    "message",
]


# ============================================================
# ТЕКСТОВЫЙ ЛОГ
# ============================================================

def get_logger(name="pipeline"):

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))

    file_handler = logging.FileHandler(PIPELINE_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger


def section(logger, title):
    logger.info("\n" + "=" * 100)
    logger.info(title)
    logger.info("=" * 100)


# ============================================================
# ЖУРНАЛ ЗАГРУЗОК
# ============================================================

def log_load(
    source,
    operation,
    status="success",
    rows=None,
    period_start=None,
    period_end=None,
    message="",
):
    """
    Добавляет одну запись в журнал загрузок.

    status: success / warning / error / skipped
    """

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    is_new = not LOAD_LOG_FILE.exists()

    with open(LOAD_LOG_FILE, "a", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)

        if is_new:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": RUN_ID,
            "source": source,
            "operation": operation,
            "period_start": period_start or "",
            "period_end": period_end or "",
            "rows": "" if rows is None else int(rows),
            "status": status,
            "message": str(message)[:500],
        })

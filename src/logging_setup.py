"""Единая настройка логирования.

В проде логи читает не человек, а сборщик логов, поэтому формат один
на все точки входа и включает время, уровень, модуль и request_id.
"""

from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    """Добавляет текущий request_id из ContextVar в каждую запись лога."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging(level: str = None) -> logging.Logger:
    level = level or os.getenv("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s [req=%(request_id)s] | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    req_filter = RequestIdFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(req_filter)
    return logging.getLogger("mlops")

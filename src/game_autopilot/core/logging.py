from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from .config import LoggingSettings

LOGGER_NAME = "autopilot"

_throttle_state: dict[str, float] = {}


def throttle(key: str, interval: float) -> bool:
    """调用方可以写日志时返回 True；同一个 key 在每个间隔内最多一次。"""
    now = time.monotonic()
    last = _throttle_state.get(key)
    if last is not None and now - last < interval:
        return False
    _throttle_state[key] = now
    return True


def setup_logging(settings: LoggingSettings) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, settings.level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", datefmt="%H:%M:%S"
    )

    if settings.console:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        logger.addHandler(console)

    try:
        log_dir = Path(settings.dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_dir / "autopilot.log", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as error:
        logger.warning("无法打开日志文件：%s", error)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    logging.getLogger("comtypes").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    return logger

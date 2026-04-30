"""Rich logging helper mirrored to the work directory."""

from __future__ import annotations

import logging
from pathlib import Path

from rich.logging import RichHandler

LOG_FORMAT = "%(asctime)s - %(filename)s:%(lineno)d - %(funcName)s - %(levelname)s - %(message)s"


class LoggingMixin:
    """Create reusable Rich/file loggers without duplicate handlers."""

    def __init__(self, logger_name: str, work_dir: Path | str | None = None) -> None:
        self.logger = self._setup_logger(logger_name=logger_name, work_dir=work_dir)

    @staticmethod
    def _setup_logger(logger_name: str, work_dir: Path | str | None = None) -> logging.Logger:
        logging.root.handlers.clear()
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        formatter = logging.Formatter(LOG_FORMAT)
        if not any(isinstance(handler, RichHandler) for handler in logger.handlers):
            rich_handler = RichHandler(
                rich_tracebacks=True,
                show_path=True,
                omit_repeated_times=False,
            )
            rich_handler.setFormatter(formatter)
            rich_handler.setLevel(logging.DEBUG)
            logger.addHandler(rich_handler)

        if work_dir is not None:
            work_path = Path(work_dir)
            work_path.mkdir(parents=True, exist_ok=True)
            log_path = work_path / "training.log"
            existing_paths = {
                Path(handler.baseFilename)
                for handler in logger.handlers
                if isinstance(handler, logging.FileHandler)
            }
            if log_path not in existing_paths:
                file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
                file_handler.setFormatter(formatter)
                file_handler.setLevel(logging.DEBUG)
                logger.addHandler(file_handler)

        return logger

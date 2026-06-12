from loguru import logger
from src.config.settings import Config

from pathlib import Path
from datetime import datetime
import sys


# Prevent duplicate logger setup
_LOGGER_INITIALIZED = False


def setup_logger():
    global _LOGGER_INITIALIZED
    if _LOGGER_INITIALIZED:
        return logger  # Already configured

    # Create log directory if it doesn't exist
    log_dir = Path(Config.LOG_DIR)

    # Current date-based log file
    current_date = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir / f"machine_logs_{current_date}.log"

    # Set log level
    log_level = "INFO" if Config.ENVIRONMENT == "production" else "DEBUG"

    # Remove default handlers
    logger.remove()

    # File logger
    logger.add(
        log_file,
        rotation="1 day",
        retention="5 days",
        compression="zip",
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        backtrace=True,
        diagnose=True,
    )

    # Console logger
    logger.add(
        sys.stdout,
        level=log_level,
        colorize=True,
        format="<level>{time:HH:mm:ss} | {level} | {message}</level>",
    )

    logger.info(f"Logger initialized with level: {log_level.upper()}")
    logger.info(f"Logging to: {log_file}")

    _LOGGER_INITIALIZED = True
    return logger


# Initialize and export logger
log = setup_logger()

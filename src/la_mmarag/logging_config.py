"""
Logging configuration for LA-MMARAG.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(
    log_level: str = "DEBUG",
    log_file: bool = True,
    log_dir: str = "logs",
    console: bool = True,
):
    """
    Configure logging for the application.
    
    Args:
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Whether to log to file
        log_dir: Directory for log files
        console: Whether to log to console
    """
    # Remove default handler
    logger.remove()
    
    # Console logging with colors
    if console:
        logger.add(
            sys.stderr,
            format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level=log_level,
            colorize=True,
        )
    
    # File logging
    if log_file:
        log_path = Path(log_dir)
        log_path.mkdir(exist_ok=True)
        
        # Main log file (rotates daily, keeps 7 days)
        logger.add(
            log_path / "la_mmarag_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
            level=log_level,
            rotation="00:00",  # Rotate at midnight
            retention="7 days",
            compression="zip",
        )
        
        # Error-only log file
        logger.add(
            log_path / "errors_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}\n{exception}",
            level="ERROR",
            rotation="00:00",
            retention="30 days",
            backtrace=True,
            diagnose=True,
        )
    
    logger.info(f"Logging configured: level={log_level}, file={log_file}, console={console}")
    return logger


def get_logger(name: str = None):
    """Get a logger instance with optional name binding."""
    if name:
        return logger.bind(name=name)
    return logger

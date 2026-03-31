"""
Logging utilities for face recognition system.
Provides console and file logging with performance metrics tracking.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: str = "INFO",
    console: bool = True,
    file_logging: bool = True
) -> logging.Logger:
    """
    Set up logger with console and file handlers.
    
    Args:
        name: Logger name (usually __name__)
        log_file: Path to log file (default: logs/face_recognition.log)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        console: Enable console logging
        file_logging: Enable file logging
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if file_logging:
        if log_file is None:
            log_dir = Path(__file__).parent.parent.parent / "logs"
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / "face_recognition.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get or create logger with default settings.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class PerformanceLogger:
    """Log performance metrics like FPS, detection time, etc."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics = {}
        self.start_time = datetime.now()
        
    def log_metric(self, name: str, value: float):
        """Log a metric value."""
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)
        
    def log_summary(self):
        """Log summary of all metrics."""
        if not self.metrics:
            return
            
        self.logger.info("=" * 60)
        self.logger.info("Performance Summary")
        self.logger.info("=" * 60)
        
        for name, values in self.metrics.items():
            if values:
                avg = sum(values) / len(values)
                min_val = min(values)
                max_val = max(values)
                self.logger.info(
                    f"{name}: avg={avg:.2f}, min={min_val:.2f}, max={max_val:.2f}"
                )
        
        elapsed = (datetime.now() - self.start_time).total_seconds()
        self.logger.info(f"Total runtime: {elapsed:.2f}s")
        self.logger.info("=" * 60)


# Default logger for the package
default_logger = setup_logger("face_recognition", level="INFO")
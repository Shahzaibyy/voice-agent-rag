# ==================== app/core/logging.py ====================
import logging
import sys
from pathlib import Path

def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure application logging"""
    
    # Create logs directory
    Path("logs").mkdir(exist_ok=True)
    
    # Configure logging format
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format))
    
    # File handler
    file_handler = logging.FileHandler("logs/app.log")
    file_handler.setFormatter(logging.Formatter(log_format))
    
    # Root logger
    logger = logging.getLogger("voice_agent")
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


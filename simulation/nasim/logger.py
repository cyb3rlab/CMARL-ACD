"""Shared logger for the NASim simulation package.

Vendored into the nasim package so that `import nasim` works after a plain
`pip install` without requiring a top-level `logger` module on PYTHONPATH.
The NASim env modules import it as `from nasim.logger import logger`.
"""
import logging
import os
from datetime import datetime

# Logs are written under ./logs relative to the current working directory.
# Creation is best-effort so importing nasim never fails on a read-only CWD.
_LOG_DIR = os.environ.get("NASIM_LOG_DIR", "./logs")
try:
    os.makedirs(_LOG_DIR, exist_ok=True)
    _can_write = True
except OSError:
    _can_write = False

logger = logging.getLogger("nasim")
logger.setLevel(logging.ERROR)

# Avoid duplicate handlers if this module is imported more than once.
if not logger.handlers:
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s: %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.ERROR)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    if _can_write:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        for fname in (f"app_debug_{timestamp}.log", f"app_info_{timestamp}.log"):
            fh = logging.FileHandler(os.path.join(_LOG_DIR, fname), encoding="utf-8")
            fh.setLevel(logging.ERROR)
            fh.setFormatter(file_formatter)
            logger.addHandler(fh)

import logging
import os
from logging.handlers import RotatingFileHandler

from config import LOG_DIR, LOG_LEVEL

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging():
    """
    Send the project's logs to the console and to logs/app.log
    (rotated at 5 MB, 3 old files kept). Safe to call more than once:
    Streamlit re-runs the script on every interaction.
    """
    root = logging.getLogger()
    if any(getattr(handler, "_rag_handler", False) for handler in root.handlers):
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler()
    file = RotatingFileHandler(
        os.path.join(LOG_DIR, "app.log"),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    for handler in (console, file):
        handler.setFormatter(formatter)
        handler._rag_handler = True
        root.addHandler(handler)

    root.setLevel(LOG_LEVEL)
    # Libraries log every HTTP request at INFO; keep only their warnings.
    for noisy in ("httpx", "openai", "urllib3", "faiss", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

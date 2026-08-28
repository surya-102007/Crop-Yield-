# ============================================================
# CROP YIELD PREDICTION SYSTEM
# Application Configuration
# ============================================================
#
# All environment-specific values live here and are read from
# environment variables (optionally loaded from a `.env` file
# in development). Nothing environment-specific should be
# hard-coded in app.py.
# ============================================================

import os
import secrets

from pathlib import Path

# Load a local .env file in development if python-dotenv is
# available. This is optional: the app must work fine without
# it (e.g. in production where real env vars are injected by
# the host/container platform).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass

BASE_DIR = Path(__file__).resolve().parent


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean-ish environment variable."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Base configuration shared by all environments."""

    # --------------------------------------------------------
    # Core Flask settings
    # --------------------------------------------------------
    ENV = os.environ.get("FLASK_ENV", "production")
    DEBUG = _env_bool("FLASK_DEBUG", default=False)

    # SECRET_KEY must be supplied via environment in production.
    # In development we fall back to a random, per-process key
    # so the app still runs, but sessions/flash messages will
    # not survive a restart. This is intentionally NOT a fixed
    # hard-coded string, which would be a security hole.
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

    # Guard against unbounded request bodies (DoS protection).
    MAX_CONTENT_LENGTH = int(
        os.environ.get("MAX_CONTENT_LENGTH", 2 * 1024 * 1024)  # 2 MB
    )

    # --------------------------------------------------------
    # Network
    # --------------------------------------------------------
    HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(os.environ.get("FLASK_PORT", 5000))

    # --------------------------------------------------------
    # Project directories
    # --------------------------------------------------------
    BASE_DIR = BASE_DIR
    DATASET_DIR = BASE_DIR / "dataset"
    MODEL_DIR = BASE_DIR / "models"
    OUTPUT_DIR = BASE_DIR / "outputs"
    EDA_OUTPUT_DIR = OUTPUT_DIR / "EDA_Analysis_Outputs"
    MODEL_EVALUATION_DIR = OUTPUT_DIR / "model_evaluation"
    REPORT_DIR = OUTPUT_DIR / "reports"

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

    # --------------------------------------------------------
    # Dataset caching (avoid re-reading the CSV on every request)
    # --------------------------------------------------------
    DATASET_CACHE_ENABLED = _env_bool("DATASET_CACHE_ENABLED", default=True)


class DevelopmentConfig(Config):
    ENV = "development"
    DEBUG = True


class ProductionConfig(Config):
    ENV = "production"
    DEBUG = False


class TestingConfig(Config):
    ENV = "testing"
    DEBUG = True
    TESTING = True
    WTF_CSRF_ENABLED = False


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config():
    """Return the config class selected by FLASK_ENV (default: production)."""
    env_name = os.environ.get("FLASK_ENV", "production").lower()
    return CONFIG_MAP.get(env_name, ProductionConfig)

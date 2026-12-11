"""Application configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LLM_MODEL = "gemini-2.5-flash"
DEFAULT_MAX_UPLOAD_MB = 50
DEFAULT_QUERY_ROW_LIMIT = 1000
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_ALLOWED_CHART_TYPES: Tuple[str, ...] = (
    "bar",
    "line",
    "scatter",
    "histogram",
    "box",
    "pie",
    "area",
)


def _get_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Parse a positive integer environment variable with a safe default."""
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        parsed = int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw_value!r}.") from exc

    if parsed < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {parsed}.")

    return parsed


def _get_csv_tuple_env(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    """Parse a comma-separated environment variable into a normalized tuple."""
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    items = tuple(item.strip().lower() for item in raw_value.split(",") if item.strip())
    return items or default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for DataLens AI."""

    app_name: str
    gemini_api_key: Optional[str]
    llm_model: str
    max_upload_mb: int
    allowed_chart_types: Tuple[str, ...]
    default_query_row_limit: int
    log_level: str
    data_dir: Path

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key)


def configure_logging(level: Optional[str] = None) -> None:
    """Configure root application logging using the configured log level."""
    resolved_name = (level or settings.log_level or DEFAULT_LOG_LEVEL).strip().upper()
    numeric_level = getattr(logging, resolved_name, logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    else:
        root_logger.setLevel(numeric_level)


_STREAMLIT_SECRET_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "APP_NAME",
    "LLM_MODEL",
    "MAX_UPLOAD_MB",
    "ALLOWED_CHART_TYPES",
    "DEFAULT_QUERY_ROW_LIMIT",
    "LOG_LEVEL",
    "DATA_DIR",
)


def _sync_streamlit_secrets() -> None:
    """Backfill missing environment variables from Streamlit `st.secrets` when available."""
    st = sys.modules.get("streamlit")
    if st is None:
        return
    try:
        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is None:
            return
        load_fn = getattr(secrets_obj, "load_if_toml_exists", None)
        if callable(load_fn) and not load_fn():
            return
        for key in _STREAMLIT_SECRET_KEYS:
            if not os.environ.get(key) and key in secrets_obj:
                val = secrets_obj[key]
                if val is not None and str(val).strip():
                    os.environ[key] = str(val).strip()
    except Exception:
        return


def load_settings(env_path: Optional[Path] = None) -> Settings:
    """Load environment variables from `.env` and Streamlit secrets, then build Settings."""
    resolved_env = env_path or (BASE_DIR / ".env")
    load_dotenv(dotenv_path=resolved_env, override=False)
    if resolved_env.exists():
        # Backfill keys that are missing or empty in os.environ so edits to `.env` take effect
        for key, value in dotenv_values(resolved_env).items():
            if value and not os.environ.get(key):
                os.environ[key] = value
    _sync_streamlit_secrets()

    raw_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    gemini_api_key = raw_api_key.strip() if raw_api_key and raw_api_key.strip() else None

    raw_model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip()
    llm_model = raw_model or DEFAULT_LLM_MODEL

    raw_app_name = os.getenv("APP_NAME", "DataLens AI").strip()
    app_name = raw_app_name or "DataLens AI"

    raw_log_level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    log_level = raw_log_level or DEFAULT_LOG_LEVEL

    raw_data_dir = os.getenv("DATA_DIR")
    data_dir = Path(raw_data_dir).expanduser() if raw_data_dir and raw_data_dir.strip() else BASE_DIR / "data"

    return Settings(
        app_name=app_name,
        gemini_api_key=gemini_api_key,
        llm_model=llm_model,
        max_upload_mb=_get_int_env("MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB, minimum=1),
        allowed_chart_types=_get_csv_tuple_env("ALLOWED_CHART_TYPES", DEFAULT_ALLOWED_CHART_TYPES),
        default_query_row_limit=_get_int_env("DEFAULT_QUERY_ROW_LIMIT", DEFAULT_QUERY_ROW_LIMIT, minimum=1),
        log_level=log_level,
        data_dir=data_dir,
    )


settings = load_settings()


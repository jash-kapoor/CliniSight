"""Client configuration loaded from Streamlit secrets or environment variables."""

from __future__ import annotations

import os

_DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"


def get_config_value(name: str, default: str = "") -> str:
    """Read a config value from st.secrets first, then environment variables."""
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            secret_val = st.secrets.get(name)
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()
    except Exception:
        pass

    env_val = os.environ.get(name)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    return default


def get_backend_url() -> str:
    """Return the configured backend URL (BACKEND_URL, API_URL, or local default)."""
    url = get_config_value("BACKEND_URL") or get_config_value("API_URL") or _DEFAULT_BACKEND_URL
    return url.rstrip("/")


def get_api_shared_secret() -> str:
    """Return the shared API key header value if configured."""
    return get_config_value("API_SHARED_SECRET", "")


def is_demo_mode() -> bool:
    """Return True when DEMO_MODE is enabled via secrets or environment."""
    raw = get_config_value("DEMO_MODE", "false").lower()
    return raw in {"1", "true", "yes", "on"}


API_URL = get_backend_url()

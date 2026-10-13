"""Settings and API-key lookup.

Everything tunable lives here so cost controls are in one place. Values can be
overridden with environment variables (or your .env file) without editing code.
The API key is never stored in Settings and never printed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
PLACEHOLDER_KEYS = {"", "your-api-key-here", "your_api_key_here", "sk-ant-..."}


@dataclass(frozen=True)
class Settings:
    model: str = "claude-haiku-5-5"
    max_input_chars: int = 24_000      # ~6k tokens; a 4-5 page lesson is usually 6k-12k chars
    max_output_tokens: int = 8_000     # hard ceiling on the reply (thinking + JSON)
    effort: str = "low"                # low | medium | high - how much the model "thinks"
    max_file_mb: int = 10
    max_pages: int = 15
    timeout_seconds: float = 90.0
    cache_dir: Path = PROJECT_ROOT / ".cache"


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    try:
        value = int(env.get(name, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Build Settings from the environment. Pass `env` in tests to avoid touching os.environ."""
    if env is None:
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env")
        except ImportError:  # python-dotenv is optional at runtime
            pass
        env = os.environ
    d = Settings()
    effort = env.get("LEARN_EFFORT", d.effort).strip().lower()
    if effort not in {"low", "medium", "high"}:
        effort = d.effort
    return Settings(
        model=env.get("LEARN_MODEL", d.model).strip() or d.model,
        max_input_chars=_int(env, "LEARN_MAX_INPUT_CHARS", d.max_input_chars),
        max_output_tokens=_int(env, "LEARN_MAX_OUTPUT_TOKENS", d.max_output_tokens),
        effort=effort,
        max_file_mb=_int(env, "LEARN_MAX_FILE_MB", d.max_file_mb),
        max_pages=_int(env, "LEARN_MAX_PAGES", d.max_pages),
        cache_dir=Path(env["LEARN_CACHE_DIR"]) if env.get("LEARN_CACHE_DIR") else d.cache_dir,
    )


def get_api_key(
    env: Optional[Mapping[str, str]] = None,
    secrets: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the API key from the environment, then Streamlit secrets, else None."""
    env = os.environ if env is None else env
    for source in (env, secrets or {}):
        try:
            key = str(source.get("ANTHROPIC_API_KEY", "")).strip()
        except Exception:  # a broken secrets object must not crash the app
            key = ""
        if key not in PLACEHOLDER_KEYS:
            return key
    return None

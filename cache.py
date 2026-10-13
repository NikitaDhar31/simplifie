"""Tiny on-disk cache so the same PDF + settings never costs credits twice."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

PROMPT_VERSION = "2"  # bump when the prompt or schema changes so old results aren't reused


def make_cache_key(text: str, model: str, max_output_tokens: int, effort: str, kind: str = "lesson") -> str:
    payload = json.dumps(
        {
            "text": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "model": model,
            "max_output_tokens": max_output_tokens,
            "effort": effort,
            "prompt_version": PROMPT_VERSION,
            "kind": kind,  # "lesson" | "section" | "overview" | "long"
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LessonCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # missing or corrupted entry = cache miss

    def put(self, key: str, entry: Dict[str, Any]) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = self._path(key).with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._path(key))
        except OSError:
            pass  # a failing cache must never break the app

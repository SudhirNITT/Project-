from __future__ import annotations

import os
from pathlib import Path


def resolve_api_keys(base_dir: Path, input_key: str | None = None) -> list[str]:
    key_file = base_dir / "gemini_keys.txt"
    candidates: list[str] = []

    if input_key and input_key.strip():
        candidates.append(input_key.strip())

    env_single = os.getenv("GEMINI_API_KEY", "").strip()
    if env_single:
        candidates.append(env_single)

    env_multi = os.getenv("GEMINI_API_KEYS", "")
    if env_multi:
        for part in env_multi.split(","):
            value = part.strip()
            if value:
                candidates.append(value)

    if key_file.exists():
        for line in key_file.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            candidates.append(value)

    deduped: list[str] = []
    seen: set[str] = set()
    for key in candidates:
        if key in seen:
            continue
        seen.add(key)
        deduped.append(key)
    return deduped

"""Settings from the environment, with `.env` as a fallback (never overrides real env vars)."""

import os
from pathlib import Path

from pydantic import BaseModel, SecretStr

ROOT = Path(__file__).resolve().parent.parent


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; blanks and # comments skipped. O(lines)."""
    if not path.exists():
        return {}
    pairs = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            pairs[key.strip()] = value.strip().strip("\"'")
    return pairs


class Settings(BaseModel):
    llm_provider: str = "gemini"
    llm_api_key: SecretStr = SecretStr("")
    agent_model: str = "gemini-3.5-flash-lite"
    judge_model: str = "gemini-3-flash-preview"
    llm_rpm: int = 14
    database_url: str | None = None
    tracing: str = "off"

    @classmethod
    def load(cls, env_file: Path = ROOT / ".env") -> "Settings":
        merged = read_env_file(env_file) | dict(os.environ)
        fields = {name: merged[name.upper()] for name in cls.model_fields if name.upper() in merged}
        return cls.model_validate({k: v for k, v in fields.items() if v != ""})

"""Versioned agent prompts. Each file starts with `<!-- version: NAME -->`."""

import re
from functools import cache
from pathlib import Path

from pydantic import BaseModel

PROMPTS_DIR = Path(__file__).resolve().parent
VERSION_RE = re.compile(r"<!--\s*version:\s*(\S+)\s*-->")


class Prompt(BaseModel):
    version: str
    text: str


@cache
def load_prompt(name: str) -> Prompt:
    """Load `prompts/<name>.md` and read its version header. O(file size)."""
    raw = (PROMPTS_DIR / f"{name}.md").read_text()
    match = VERSION_RE.search(raw)
    if match is None:
        raise ValueError(f"prompt {name} has no <!-- version: ... --> header")
    return Prompt(version=match.group(1), text=VERSION_RE.sub("", raw, count=1).strip())

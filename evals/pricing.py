"""Token cost in INR from pricing.yaml."""

import logging
from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from agent.schemas import Usage

PRICING_PATH = Path(__file__).resolve().parent.parent / "pricing.yaml"
log = logging.getLogger(__name__)


class Price(BaseModel):
    input: float  # USD per 1M tokens
    output: float


class Pricing(BaseModel):
    usd_to_inr: float
    models: dict[str, Price]


@cache
def load_pricing(path: Path = PRICING_PATH) -> Pricing:
    return Pricing.model_validate(yaml.safe_load(path.read_text()))


def cost_inr(model: str, usage: Usage, pricing: Pricing | None = None) -> float:
    """INR cost of one call's tokens; 0 (with a warning) for unknown models. O(1)."""
    pricing = pricing or load_pricing()
    price = pricing.models.get(model)
    if price is None:
        log.warning("no price for model %s in pricing.yaml; cost counted as 0", model)
        return 0.0
    usd = (usage.input_tokens * price.input + usage.output_tokens * price.output) / 1_000_000
    return usd * pricing.usd_to_inr

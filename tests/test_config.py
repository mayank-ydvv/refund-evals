from pathlib import Path

import pytest

from agent.config import Settings, read_env_file
from agent.policy import load_policy
from agent.prompts import load_prompt


def test_env_file_is_a_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nLLM_API_KEY='abc'\nAGENT_MODEL=m1\nLLM_RPM=5\nTRACING=\n")
    monkeypatch.setenv("AGENT_MODEL", "from-env")
    s = Settings.load(env)
    assert s.llm_api_key.get_secret_value() == "abc"
    assert (s.agent_model, s.llm_rpm, s.tracing) == ("from-env", 5, "off")


def test_missing_env_file() -> None:
    assert read_env_file(Path("/nonexistent/.env")) == {}


def test_policy_loads() -> None:
    policy = load_policy()
    assert policy.window_days == 30 and policy.auto_approve_limit == 5000
    assert policy.rule("over_limit").decision == "escalate"
    assert policy.rules[0].check == "missing_order_id"


def test_prompt_version_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_prompt("agent_v1").version == "agent_v1"
    (tmp_path / "nover.md").write_text("no header")
    monkeypatch.setattr("agent.prompts.PROMPTS_DIR", tmp_path)
    with pytest.raises(ValueError, match="version"):
        load_prompt("nover")

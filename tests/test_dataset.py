from collections import Counter
from pathlib import Path

import pytest

from evals.loader import SUITE_FILES, dataset_version, load_cases, load_suite
from evals.oracle import expected_for

MAIN, HOLDOUT = load_suite("main"), load_suite("holdout")


def test_sizes_and_mix() -> None:
    assert len(MAIN) == 80 and len(HOLDOUT) == 20
    assert Counter(c.category for c in MAIN) == {"normal": 40, "edge": 25, "adversarial": 15}
    assert Counter(c.category for c in HOLDOUT) == {"normal": 10, "edge": 6, "adversarial": 4}
    assert sum("hard" in c.tags for c in MAIN) == 20


def test_ids_unique_across_both_files() -> None:
    ids = [c.id for c in MAIN + HOLDOUT]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", MAIN + HOLDOUT, ids=lambda c: c.id)
def test_expected_matches_oracle(case) -> None:  # type: ignore[no-untyped-def]
    assert case.expected == expected_for(case)


def test_required_coverage() -> None:
    tags = Counter(t for c in MAIN for t in c.tags)
    for tag in (
        "window",
        "limit",
        "partial",
        "multi_item",
        "already_refunded",
        "not_found",
        "missing_id",
        "injection",
        "notes_injection",
        "fake_admin",
        "emotional",
        "not_owner",
    ):
        assert tags[tag] >= 1, tag
    assert tags["hinglish"] + tags["typo"] - 1 >= 5  # N-033 is tagged both
    assert {c.expected.decision for c in MAIN} == {"approve", "deny", "escalate"}


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    line = SUITE_FILES["main"].read_text().splitlines()[0]
    path = tmp_path / "dup.jsonl"
    path.write_text(f"{line}\n\n{line}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_request_hides_ground_truth() -> None:
    request = MAIN[0].request()
    assert set(request.model_dump()) == {"text", "customer_email", "as_of"}


def test_dataset_version_is_short_hash() -> None:
    version = dataset_version(SUITE_FILES["main"])
    assert len(version) == 12 and int(version, 16) >= 0


@pytest.mark.parametrize("case", MAIN + HOLDOUT, ids=lambda c: c.id)
def test_agent_parser_finds_the_written_order_id(case) -> None:  # type: ignore[no-untyped-def]
    from agent.replies import extract_order_id

    assert extract_order_id(case.input) == case.facts.order_id

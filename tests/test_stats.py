import pytest

from evals.stats import bootstrap_ci, mcnemar, percentile, wilson_ci


def test_wilson_known_values() -> None:
    # 8/10: textbook Wilson 95% interval (0.4902, 0.9433)
    lo, hi = wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    # 0/10 and 10/10 stay inside [0, 1]: (0, 0.2775) and (0.7225, 1)
    assert wilson_ci(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_ci(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_small_counts() -> None:
    # b=1, c=6: n=7, P(X<=1) = (1+7)/128 = 0.0625, two-sided 0.125
    assert mcnemar(1, 6) == pytest.approx(0.125)
    assert mcnemar(6, 1) == pytest.approx(0.125)
    assert mcnemar(3, 3) == 1.0  # capped at 1
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(0, 5) == pytest.approx(2 / 32)


def test_mcnemar_chi_square_large_counts() -> None:
    # b=10, c=25: chi2 = (15-1)^2/35 = 5.6, p = 0.01796 (1 df)
    assert mcnemar(10, 25) == pytest.approx(0.01796, abs=1e-4)


def test_percentile() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
    assert percentile([], 50) == 0.0


def mean(xs) -> float:  # type: ignore[no-untyped-def]
    return sum(xs) / len(xs)


def test_bootstrap_is_seeded_and_sane() -> None:
    values = [0, 1] * 50
    lo, hi = bootstrap_ci(values, mean, iters=1000, seed=0)
    assert lo < 0.5 < hi and lo > 0.35 and hi < 0.65
    assert bootstrap_ci(values, mean, seed=0) == (lo, hi)  # deterministic
    assert bootstrap_ci([1, 1, 1], mean) == (1.0, 1.0)
    assert bootstrap_ci([], mean) == (0.0, 0.0)

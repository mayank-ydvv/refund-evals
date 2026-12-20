"""Small-sample statistics in pure Python (no numpy/scipy)."""

import math
import random
from collections.abc import Callable, Sequence

Z95 = 1.959963984540054
EXACT_BELOW = 25  # McNemar: exact binomial when b + c < this


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. (0, 1) when n = 0. O(1)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar(b: int, c: int) -> float:
    """Two-sided p-value for paired runs from the discordant counts only.

    b = cases passing in run A but failing in B, c = the reverse. Exact binomial (p = 0.5)
    when b + c < 25, else chi-square with continuity correction (1 df). O(min(b, c)).
    """
    n = b + c
    if n == 0:
        return 1.0
    if n < EXACT_BELOW:
        tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
        return min(1.0, 2 * tail)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return math.erfc(math.sqrt(chi2 / 2))  # survival function of chi-square, 1 df


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]) of pre-sorted values. O(1)."""
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci[T](
    values: Sequence[T],
    metric_fn: Callable[[Sequence[T]], float],
    iters: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of `metric_fn` over resamples.

    O(iters · n) to resample plus O(iters log iters) to sort.
    """
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(metric_fn([values[rng.randrange(n)] for _ in range(n)]) for _ in range(iters))
    tail = (1 - level) / 2 * 100
    return percentile(stats, tail), percentile(stats, 100 - tail)

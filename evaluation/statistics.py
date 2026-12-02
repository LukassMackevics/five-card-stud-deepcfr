from __future__ import annotations

"""Small dependency-free statistical helpers used by final evaluation."""

import math
from typing import Iterable

import numpy as np


def mean_ci_bootstrap(
    values: Iterable[float],
    *,
    seed: int,
    resamples: int = 20_000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    x = np.asarray(list(values), dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(x.mean())
    if x.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(int(seed))
    chunk = 1000
    means: list[np.ndarray] = []
    remaining = int(resamples)
    while remaining > 0:
        n = min(chunk, remaining)
        indices = rng.integers(0, x.size, size=(n, x.size))
        means.append(x[indices].mean(axis=1))
        remaining -= n
    boot = np.concatenate(means)
    low = float(np.quantile(boot, alpha / 2.0))
    high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return mean, low, high


def sign_flip_pvalue(
    differences: Iterable[float],
    *,
    seed: int,
    permutations: int = 50_000,
) -> float:
    d = np.asarray(list(differences), dtype=np.float64)
    if d.size == 0:
        return float("nan")
    observed = abs(float(d.mean()))
    rng = np.random.default_rng(int(seed))
    extreme = 0
    done = 0
    batch = 1000
    while done < int(permutations):
        n = min(batch, int(permutations) - done)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n, d.size))
        means = np.abs((signs * d).mean(axis=1))
        extreme += int(np.sum(means >= observed - 1e-15))
        done += n
    return float((extreme + 1) / (int(permutations) + 1))


def cohen_dz(differences: Iterable[float]) -> float:
    d = np.asarray(list(differences), dtype=np.float64)
    if d.size < 2:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    return float(d.mean() / sd) if sd > 0 else float("inf") if d.mean() > 0 else 0.0


def win_tie_loss(differences: Iterable[float], tol: float = 1e-12) -> tuple[int, int, int]:
    wins = ties = losses = 0
    for value in differences:
        if value > tol:
            wins += 1
        elif value < -tol:
            losses += 1
        else:
            ties += 1
    return wins, ties, losses


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    finite = [(key, float(value)) for key, value in pvalues.items() if math.isfinite(float(value))]
    ordered = sorted(finite, key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, value) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * value)
        running = max(running, candidate)
        adjusted[key] = running
    for key, value in pvalues.items():
        if key not in adjusted:
            adjusted[key] = float(value)
    return adjusted

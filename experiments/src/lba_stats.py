"""Task-level paired inference shared by the post-lock (B1-B6) analyses.

Same estimators as analyze_suite.py (median paired difference, task bootstrap,
Wilcoxon signed-rank with Pratt zeros) and analyze_major_revision.py (two-stage
hierarchical bootstrap over factorial cells, then tasks within cells).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from analyze_suite import bootstrap_interval, holm_adjust, paired_rank_biserial

HIER_DRAWS = 20_000
HIER_SEED = 20261029


def paired_summary(benefit: np.ndarray, draws: int = 10_000, seed: int = 2027) -> dict:
    benefit = np.asarray(benefit, dtype=float)
    if len(benefit) == 0:
        return {"tasks": 0}
    low, high = bootstrap_interval(benefit, draws, seed) if len(benefit) > 1 else (np.nan, np.nan)
    if np.allclose(benefit, 0) or len(benefit) < 2:
        p_value = 1.0
    else:
        p_value = float(wilcoxon(benefit, alternative="two-sided", zero_method="pratt").pvalue)
    return {
        "tasks": int(len(benefit)),
        "median_benefit": float(np.median(benefit)),
        "mean_benefit": float(np.mean(benefit)),
        "ci95_low": low,
        "ci95_high": high,
        "wins": int(np.sum(benefit > 1e-12)),
        "ties": int(np.sum(np.abs(benefit) <= 1e-12)),
        "losses": int(np.sum(benefit < -1e-12)),
        "rank_biserial": paired_rank_biserial(benefit),
        "p_value": p_value,
    }


def hierarchical_interval(
    benefit_by_task: dict[str, float],
    cell_of_task: dict[str, tuple],
    draws: int = HIER_DRAWS,
    seed: int = HIER_SEED,
) -> tuple[float, float]:
    cells: dict[tuple, list[str]] = defaultdict(list)
    for task, value in benefit_by_task.items():
        if task in cell_of_task:
            cells[cell_of_task[task]].append(task)
    keys = sorted(cells)
    if len(keys) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for index in range(draws):
        picked = rng.integers(0, len(keys), size=len(keys))
        values = []
        for cell_index in picked:
            tasks = cells[keys[int(cell_index)]]
            chosen = rng.integers(0, len(tasks), size=len(tasks))
            values.extend(benefit_by_task[tasks[int(t)]] for t in chosen)
        samples[index] = np.median(values)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


__all__ = ["paired_summary", "hierarchical_interval", "holm_adjust", "HIER_DRAWS", "HIER_SEED"]

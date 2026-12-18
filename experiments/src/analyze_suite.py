from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import wilcoxon


DEFAULT_COMPARATORS = [
    "signed_consensus_kmeans",
    "matched_evolutionary",
    "centered_embedding_kmeans_silhouette",
    "lba_sba_medoid",
]
METRICS = {
    "v_measure": 1.0,
    "ari": 1.0,
    "k_error": -1.0,
    "language_nmi": -1.0,
    "runtime_seconds": -1.0,
}


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def bootstrap_interval(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(low), float(high)


def paired_rank_biserial(values: np.ndarray) -> float:
    nonzero = values[~np.isclose(values, 0.0)]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-level inference for the SIB suite")
    parser.add_argument("suite", type=Path)
    parser.add_argument("--target", default="lba_sba_prototype_bees")
    parser.add_argument("--comparators", nargs="+", default=DEFAULT_COMPARATORS)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    data = pd.read_csv(args.suite / "task-medians.csv")
    rows = []
    for metric, direction in METRICS.items():
        metric_rows = []
        for comparator in args.comparators:
            paired = (
                data[data.method.isin([args.target, comparator])]
                .pivot(index="task_id", columns="method", values=metric)
                .dropna()
            )
            if args.target not in paired or comparator not in paired:
                continue
            raw_difference = paired[args.target].to_numpy() - paired[comparator].to_numpy()
            benefit = direction * raw_difference
            low, high = bootstrap_interval(
                benefit, args.bootstrap_draws, args.seed + len(rows) + len(metric_rows)
            )
            if np.allclose(benefit, 0):
                statistic, p_value = 0.0, 1.0
            else:
                test = wilcoxon(benefit, alternative="two-sided", zero_method="pratt")
                statistic, p_value = float(test.statistic), float(test.pvalue)
            metric_rows.append(
                {
                    "metric": metric,
                    "target": args.target,
                    "comparator": comparator,
                    "tasks": len(paired),
                    "mean_benefit": float(np.mean(benefit)),
                    "median_benefit": float(np.median(benefit)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "wins": int(np.sum(benefit > 1e-12)),
                    "ties": int(np.sum(np.abs(benefit) <= 1e-12)),
                    "losses": int(np.sum(benefit < -1e-12)),
                    "rank_biserial": paired_rank_biserial(benefit),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                }
            )
        adjusted = holm_adjust([row["p_value"] for row in metric_rows])
        for row, value in zip(metric_rows, adjusted):
            row["holm_p_value"] = value
        rows.extend(metric_rows)

    result = pd.DataFrame(rows)
    result.to_csv(args.suite / "paired-inference.csv", index=False)
    (args.suite / "paired-inference.tex").write_text(
        result.to_latex(index=False, float_format=lambda value: f"{value:.4f}"),
        encoding="utf-8",
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

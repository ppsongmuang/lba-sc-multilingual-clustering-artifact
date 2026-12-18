from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


EXP_ROOT = Path(__file__).resolve().parents[1]
SOURCE = EXP_ROOT / "results" / "xglue-prospective-v1"
TARGET = "lba_sba_prototype_bees"
COMPARATORS = [
    "centered_embedding_kmeans_silhouette",
    "signed_consensus_kmeans",
    "matched_evolutionary",
]
BOOTSTRAPS = 20_000
RNG_SEED = 20261029


def interval(values: np.ndarray) -> tuple[float, float]:
    return tuple(np.quantile(values, [0.025, 0.975]).astype(float))


def ordinary_bootstrap(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    return np.median(values[indices], axis=1)


def hierarchical_bootstrap(
    frame: pd.DataFrame, value_column: str, rng: np.random.Generator
) -> np.ndarray:
    profiles = sorted(frame.profile.unique())
    by_profile = {
        profile: frame.loc[frame.profile == profile, value_column].to_numpy(float)
        for profile in profiles
    }
    estimates = np.empty(BOOTSTRAPS)
    for replicate in range(BOOTSTRAPS):
        selected_profiles = rng.choice(profiles, size=len(profiles), replace=True)
        sampled: list[float] = []
        for profile in selected_profiles:
            values = by_profile[str(profile)]
            sampled.extend(rng.choice(values, size=len(values), replace=True))
        estimates[replicate] = np.median(sampled)
    return estimates


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    denominator = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denominator)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def main() -> None:
    runs = pd.read_csv(SOURCE / "suite-runs.csv")
    task = (
        runs.groupby(
            ["task_id", "profile", "data_seed", "method"], as_index=False
        ).median(numeric_only=True)
    )
    summary = pd.read_csv(SOURCE / "suite-summary.csv")
    timing = pd.read_csv(SOURCE / "stage-timings.csv")
    target = task.loc[task.method == TARGET].set_index("task_id")
    rng = np.random.default_rng(RNG_SEED)
    comparison_rows: list[dict[str, object]] = []
    for comparator in COMPARATORS:
        other = task.loc[task.method == comparator].set_index("task_id")
        joined = target.join(other, lsuffix="_target", rsuffix="_comparator")
        joined["profile"] = joined.profile_target
        joined["v_difference"] = joined.v_measure_target - joined.v_measure_comparator
        joined["k_improvement"] = joined.k_error_comparator - joined.k_error_target
        row: dict[str, object] = {
            "target": TARGET,
            "comparator": comparator,
            "tasks": len(joined),
        }
        for metric, column in [
            ("v_measure", "v_difference"),
            ("k_error", "k_improvement"),
        ]:
            values = joined[column].to_numpy(float)
            ordinary = ordinary_bootstrap(values, rng)
            hierarchical = hierarchical_bootstrap(joined.reset_index(), column, rng)
            try:
                p_value = float(wilcoxon(values, alternative="two-sided", method="auto").pvalue)
            except ValueError:
                p_value = 1.0
            row.update(
                {
                    f"{metric}_paired_median": float(np.median(values)),
                    f"{metric}_ordinary_ci_low": interval(ordinary)[0],
                    f"{metric}_ordinary_ci_high": interval(ordinary)[1],
                    f"{metric}_hierarchical_ci_low": interval(hierarchical)[0],
                    f"{metric}_hierarchical_ci_high": interval(hierarchical)[1],
                    f"{metric}_wins": int(np.sum(values > 0)),
                    f"{metric}_ties": int(np.sum(values == 0)),
                    f"{metric}_losses": int(np.sum(values < 0)),
                    f"{metric}_wilcoxon_p": p_value,
                    f"{metric}_rank_biserial": rank_biserial(values),
                }
            )
        comparison_rows.append(row)

    for metric in ["v_measure", "k_error"]:
        adjusted = holm_adjust(
            [float(row[f"{metric}_wilcoxon_p"]) for row in comparison_rows]
        )
        for row, value in zip(comparison_rows, adjusted):
            row[f"{metric}_holm_p"] = value

    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(SOURCE / "prospective-paired-comparisons.csv", index=False)
    timing_summary = {
        column: {
            "median": float(timing[column].median()),
            "minimum": float(timing[column].min()),
            "maximum": float(timing[column].max()),
        }
        for column in [
            "dataset_load_and_sampling_seconds",
            "primary_embedding_seconds",
            "secondary_embedding_seconds",
            "language_residualization_seconds",
            "signed_graph_mining_seconds",
            "end_to_end_task_seconds",
        ]
    }
    audit = {
        "protocol": "xglue-nc-prospective-v1",
        "bootstrap_replicates": BOOTSTRAPS,
        "random_seed": RNG_SEED,
        "completed_tasks": int(runs.task_id.nunique()),
        "search_seeds_per_task": int(runs.seed.nunique()),
        "methods": summary.to_dict(orient="records"),
        "comparisons": comparisons.to_dict(orient="records"),
        "timing": timing_summary,
    }
    (SOURCE / "prospective-analysis.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()

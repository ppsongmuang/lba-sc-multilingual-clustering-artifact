"""Paired task-level analysis of the B3-B6 post-lock runs.

Protocol: experiments/protocols/b3-b6-postlock-v1.json. Each comparison takes
task medians over search seeds and reports the paired median benefit, task
bootstrap interval, Wilcoxon signed-rank p-value (Holm-adjusted within each
block and metric), rank-biserial effect and, where the suite has factorial
cells, the two-stage hierarchical bootstrap interval.

Usage:
  python analyze_postlock.py b3 <b3-output-dir> --suite <suite-dir>
  python analyze_postlock.py variants <variant-output-dir> --suite <suite-dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lba_stats import hierarchical_interval, holm_adjust, paired_summary
from replay_common import completed_tasks, suite_factors

LBA = "lba_sba_prototype_bees"
METRICS = ["v_measure", "ari", "selected_k", "k_error", "language_nmi"]


def locked_runs(suite: Path) -> pd.DataFrame:
    frames = []
    for task_dir in completed_tasks(suite):
        runs = pd.read_csv(task_dir / "runs.csv")
        runs["task_id"] = task_dir.name
        frames.append(runs)
    return pd.concat(frames, ignore_index=True)


def task_medians(runs: pd.DataFrame, column: str) -> pd.DataFrame:
    keep = [m for m in METRICS if m in runs.columns]
    return runs.groupby(["task_id", column], as_index=False)[keep].median()


def compare(target: pd.DataFrame, reference: pd.DataFrame, cells: dict, label: str, ref_label: str) -> list[dict]:
    target = target.set_index("task_id")
    reference = reference.set_index("task_id")
    common = target.index.intersection(reference.index)
    rows = []
    for metric, sign in (("v_measure", 1.0), ("ari", 1.0), ("k_error", -1.0), ("language_nmi", -1.0)):
        if metric not in target.columns or metric not in reference.columns:
            continue
        benefit = sign * (target.loc[common, metric] - reference.loc[common, metric])
        benefit = benefit.dropna()
        row = {"method": label, "reference": ref_label, "metric": metric,
               "benefit_sign": "higher-is-better" if sign > 0 else "lower-is-better (reference minus method)",
               **paired_summary(benefit.to_numpy())}
        if cells and len(benefit) > 1:
            low, high = hierarchical_interval(benefit.to_dict(), cells)
            row["hier_ci95_low"], row["hier_ci95_high"] = low, high
        rows.append(row)
    return rows


def cells_for(suite: Path) -> dict:
    factors = suite_factors(suite)
    return {t: (f["topic_count"], f["language_count"], f["prevalence"]) for t, f in factors.items()}


def finish(rows: list[dict], output: Path, name: str, medians: pd.DataFrame) -> None:
    table = pd.DataFrame(rows)
    if not table.empty:
        table["holm_p"] = np.nan
        for metric, group in table.groupby("metric"):
            table.loc[group.index, "holm_p"] = holm_adjust(group["p_value"].to_numpy())
    table.to_csv(output / f"{name}-paired.csv", index=False)
    medians.to_csv(output / f"{name}-task-medians.csv", index=False)
    summary = medians.groupby(medians.columns[1])[[m for m in METRICS if m in medians.columns]].median()
    summary.to_csv(output / f"{name}-summary.csv")
    print(summary.round(4).to_string())
    cols = ["method", "reference", "metric", "tasks", "median_benefit", "ci95_low", "ci95_high",
            "wins", "losses", "holm_p"] + [c for c in ("hier_ci95_low", "hier_ci95_high") if c in table]
    print(table[cols].round(4).to_string(index=False))


def run_b3(output: Path, suite: Path) -> None:
    base = pd.read_csv(output / "baseline-runs.csv")
    base = base[base["error"].isna()] if "error" in base else base
    locked = locked_runs(suite)
    keep = locked[locked.method.isin([LBA, "centered_embedding_kmeans_silhouette"])]
    allruns = pd.concat([base, keep], ignore_index=True)
    medians = task_medians(allruns, "method")
    cells = cells_for(suite)
    rows = []
    target = medians[medians.method == LBA]
    for method in sorted(set(base.method)):
        rows += compare(target, medians[medians.method == method], cells, LBA, method)
    finish(rows, output, "b3", medians)


def run_variants(output: Path, suite: Path) -> None:
    var = pd.read_csv(output / "variant-runs.csv").rename(columns={"variant": "method"})
    abstained = var["abstained"].astype(str).str.lower() == "true"
    if abstained.any():
        counts = var[abstained].groupby("method").task_id.nunique()
        print("abstained (task count) per variant:", counts.to_dict())
        counts.to_csv(output / "variants-abstentions.csv")
    var = var[~abstained]
    locked = locked_runs(suite)
    keep = locked[locked.method.isin([LBA, "matched_evolutionary", "centered_embedding_kmeans_silhouette"])]
    allruns = pd.concat([var, keep], ignore_index=True)
    medians = task_medians(allruns, "method")
    cells = cells_for(suite)
    rows = []
    references = {
        "leace_lba": [LBA], "leace_silhouette": ["centered_embedding_kmeans_silhouette"],
        "noisy05_lba": [LBA], "noisy10_lba": [LBA], "noisy20_lba": [LBA],
        "subsample_stability_lba": [LBA], "single_encoder_graph_lba": [LBA],
        "scouts_lba": ["matched_evolutionary", LBA],
        "bees_lloyd_matched": ["evo_lloyd_counted", LBA],
        "scouts_lloyd_matched": ["evo_lloyd_counted", LBA],
        "evo_lloyd_counted": ["matched_evolutionary"],
    }
    for method in sorted(set(var.method)):
        for ref in references.get(method, [LBA]):
            if ref in set(medians.method):
                rows += compare(medians[medians.method == method], medians[medians.method == ref], cells, method, ref)
    finish(rows, output, "variants", medians)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["b3", "variants"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args()
    (run_b3 if args.kind == "b3" else run_variants)(args.output, args.suite)


if __name__ == "__main__":
    main()

"""Summaries, dev lock and paired inference for B2 (protocol b2-selection-rule-v1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lba_stats import hierarchical_interval, paired_summary
from replay_common import suite_factors
from selection_rules import LOCKED_RULE, REPULSION_MS

BASELINES = ["centered_embedding_kmeans_silhouette", "centered_embedding_oracle_k"]


def task_medians(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["task_id", "family", "rule"], as_index=False)[
            ["v_measure", "ari", "selected_k", "k_error", "language_nmi"]
        ]
        .median()
    )


def rank_rules(medians: pd.DataFrame, family: str, rules: list[str]) -> pd.DataFrame:
    table = (
        medians[(medians.family == family) & medians.rule.isin(rules)]
        .groupby("rule", as_index=False)
        .agg(v_median=("v_measure", "median"), kerr_median=("k_error", "median"),
             v_mean=("v_measure", "mean"), kerr_mean=("k_error", "mean"))
    )
    table["v_rounded"] = (table.v_median / 0.001).round().astype(int)
    table["is_locked"] = table.rule == LOCKED_RULE
    return table.sort_values(
        ["v_rounded", "kerr_median", "is_locked"], ascending=[False, True, False]
    ).reset_index(drop=True)


def comparisons(medians: pd.DataFrame, cells: dict, reference_rules: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for family in ["lba_sc", "signed_kmeans"]:
        fam = medians[medians.family == family]
        for rule in sorted(fam.rule.unique()):
            target = fam[fam.rule == rule].set_index("task_id")
            for ref_family, ref_rule in reference_rules:
                if ref_family == family and ref_rule == rule:
                    continue
                ref = medians[(medians.family == ref_family) & (medians.rule == ref_rule)].set_index("task_id")
                common = target.index.intersection(ref.index)
                for metric, sign in (("v_measure", 1.0), ("k_error", -1.0)):
                    benefit = sign * (target.loc[common, metric] - ref.loc[common, metric])
                    row = {
                        "family": family, "rule": rule, "reference": f"{ref_family}:{ref_rule}",
                        "metric": metric, **paired_summary(benefit.to_numpy()),
                    }
                    if cells:
                        low, high = hierarchical_interval(benefit.to_dict(), cells)
                        row["hier_ci95_low"], row["hier_ci95_high"] = low, high
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Directory with rule-runs.csv")
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument("--write-lock", action="store_true", help="Development lock step")
    args = parser.parse_args()

    runs = pd.read_csv(args.replay / "rule-runs.csv")
    if "reproduces_locked" not in runs.columns:
        runs["reproduces_locked"] = np.nan
    medians = task_medians(runs)
    medians.to_csv(args.replay / "rule-task-medians.csv", index=False)
    summary = (
        medians.groupby(["family", "rule"], as_index=False)
        .agg(tasks=("task_id", "nunique"), v_median=("v_measure", "median"),
             ari_median=("ari", "median"), k_median=("selected_k", "median"),
             kerr_median=("k_error", "median"), kerr_mean=("k_error", "mean"))
    )
    summary.to_csv(args.replay / "rule-summary.csv", index=False)
    locked = runs[(runs.rule == LOCKED_RULE) & runs.reproduces_locked.notna()]
    reproduction = {
        family: {"checked": int(len(g)), "reproduced": int(g.reproduces_locked.astype(bool).sum())}
        for family, g in locked.groupby("family")
    }
    cells = {}
    manifest = args.task_manifest or (args.replay / "tasks" / "task-manifest.json")
    if manifest.exists():
        factors = suite_factors(manifest.parent)
        cells = {t: (f["topic_count"], f["language_count"], f["prevalence"]) for t, f in factors.items()}
    comp = comparisons(
        medians, cells,
        [("lba_sc", LOCKED_RULE), ("signed_kmeans", LOCKED_RULE), ("baseline", BASELINES[0])],
    )
    comp.to_csv(args.replay / "rule-paired-comparisons.csv", index=False)
    result = {"reproduction_of_locked_rule": reproduction, "tasks": int(medians.task_id.nunique())}
    if args.write_lock:
        all_rules = sorted(medians[medians.family == "lba_sc"].rule.unique())
        ranking = rank_rules(medians, "lba_sc", all_rules)
        repulsion = rank_rules(medians, "lba_sc", [f"repulsion_test_m{m}" for m in REPULSION_MS])
        ranking.to_csv(args.replay / "dev-rule-ranking.csv", index=False)
        result.update(
            {
                "protocol": "b2-selection-rule-v1",
                "dev_selected_rule": str(ranking.rule.iloc[0]),
                "dev_selected_repulsion_rule": str(repulsion.rule.iloc[0]),
                "locked_rule": LOCKED_RULE,
                "criterion": "median task-median V-measure (0.001 resolution), then median |K error|, then locked rule",
                "ranking_top5": ranking.head(5).drop(columns=["v_rounded"]).to_dict(orient="records"),
            }
        )
        (args.replay.parent / "lock.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.replay / "analysis.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    print(summary[summary.family != "baseline"].sort_values(["family", "v_median"], ascending=False).to_string(index=False))
    print(summary[summary.family == "baseline"].to_string(index=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


EXP_ROOT = Path(__file__).resolve().parents[1]
SOURCE = EXP_ROOT / "results" / "sib-confirmatory-journal-v1"
OUTPUT = EXP_ROOT / "results" / "reviewer-major-revision-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "lba_sba_prototype_bees"
COMPARATORS = [
    "centered_embedding_kmeans_silhouette",
    "signed_consensus_kmeans",
    "matched_evolutionary",
]
METHODS = [TARGET, *COMPARATORS]
BOOTSTRAPS = 20_000
RNG_SEED = 20261029


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = len(values)
    return -sum((count / total) * math.log(count / total) for count in counts.values())


def nmi_arithmetic(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("NMI inputs must be nonempty and aligned")
    left_counts = Counter(left)
    right_counts = Counter(right)
    joint_counts = Counter(zip(left, right))
    total = len(left)
    mutual_information = 0.0
    for (left_value, right_value), count in joint_counts.items():
        p_joint = count / total
        p_left = left_counts[left_value] / total
        p_right = right_counts[right_value] / total
        mutual_information += p_joint * math.log(p_joint / (p_left * p_right))
    denominator = (entropy(left) + entropy(right)) / 2
    return 0.0 if denominator == 0 else mutual_information / denominator


def within_topic_language_nmi(path: Path) -> float:
    rows = read_csv(path)
    by_topic: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_topic[row["gold_topic"]].append(row)
    total = len(rows)
    weighted = 0.0
    for topic_rows in by_topic.values():
        score = nmi_arithmetic(
            [row["predicted_cluster"] for row in topic_rows],
            [row["language"] for row in topic_rows],
        )
        weighted += (len(topic_rows) / total) * score
    return weighted


task_rows = read_csv(SOURCE / "task-medians.csv")
task_values: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
task_factors: dict[str, dict[str, object]] = {}
for row in task_rows:
    method = row["method"]
    if method not in METHODS:
        continue
    task_id = row["task_id"]
    task_values[task_id][method] = {
        "v_measure": float(row["v_measure"]),
        "k_error": float(row["k_error"]),
    }
    task_factors[task_id] = {
        "topic_count": int(float(row["topic_count"])),
        "language_count": int(float(row["language_count"])),
        "prevalence": "longtail" if "-longtail-" in task_id else "balanced",
        "data_seed": int(float(row["data_seed"])),
    }

complete_tasks = sorted(
    task_id for task_id, values in task_values.items() if all(method in values for method in METHODS)
)
if len(complete_tasks) != 36:
    raise RuntimeError(f"Expected 36 complete confirmatory tasks, found {len(complete_tasks)}")

cells: dict[tuple[int, int, str], list[str]] = defaultdict(list)
for task_id in complete_tasks:
    factors = task_factors[task_id]
    cell = (factors["topic_count"], factors["language_count"], factors["prevalence"])
    cells[cell].append(task_id)
cell_keys = sorted(cells)
if len(cell_keys) != 18 or any(len(cells[key]) != 2 for key in cell_keys):
    raise RuntimeError("Expected 18 factorial cells with two data-seed replicates each")

rng = np.random.default_rng(RNG_SEED)
hierarchical_rows: list[dict[str, object]] = []
for comparator in COMPARATORS:
    for metric in ("v_measure", "k_error"):
        benefit = {
            task_id: (
                task_values[task_id][TARGET][metric] - task_values[task_id][comparator][metric]
                if metric == "v_measure"
                else task_values[task_id][comparator][metric] - task_values[task_id][TARGET][metric]
            )
            for task_id in complete_tasks
        }
        observed = float(np.median([benefit[task_id] for task_id in complete_tasks]))
        samples = np.empty(BOOTSTRAPS, dtype=float)
        for index in range(BOOTSTRAPS):
            sampled_cells = rng.choice(len(cell_keys), size=len(cell_keys), replace=True)
            sampled_benefits: list[float] = []
            for cell_index in sampled_cells:
                candidates = cells[cell_keys[int(cell_index)]]
                sampled_tasks = rng.choice(candidates, size=len(candidates), replace=True)
                sampled_benefits.extend(benefit[str(task_id)] for task_id in sampled_tasks)
            samples[index] = np.median(sampled_benefits)
        hierarchical_rows.append(
            {
                "metric": metric,
                "target": TARGET,
                "comparator": comparator,
                "tasks": len(complete_tasks),
                "factorial_cells": len(cell_keys),
                "median_benefit": observed,
                "hierarchical_ci95_low": float(np.quantile(samples, 0.025)),
                "hierarchical_ci95_high": float(np.quantile(samples, 0.975)),
                "bootstrap_replicates": BOOTSTRAPS,
                "rng_seed": RNG_SEED,
            }
        )
write_csv(OUTPUT / "hierarchical-bootstrap.csv", hierarchical_rows)

leave_one_rows: list[dict[str, object]] = []
for factor in ("topic_count", "language_count"):
    levels = sorted({task_factors[task_id][factor] for task_id in complete_tasks})
    for omitted in levels:
        retained = [task_id for task_id in complete_tasks if task_factors[task_id][factor] != omitted]
        benefits = [
            task_values[task_id][TARGET]["v_measure"]
            - task_values[task_id]["centered_embedding_kmeans_silhouette"]["v_measure"]
            for task_id in retained
        ]
        leave_one_rows.append(
            {
                "omitted_factor": factor,
                "omitted_level": omitted,
                "retained_tasks": len(retained),
                "median_v_measure_benefit_vs_centered": float(np.median(benefits)),
                "wins": int(sum(value > 0 for value in benefits)),
                "ties": int(sum(value == 0 for value in benefits)),
                "losses": int(sum(value < 0 for value in benefits)),
            }
        )
write_csv(OUTPUT / "leave-one-factor-out.csv", leave_one_rows)

conditional_run_rows: list[dict[str, object]] = []
for task_id in complete_tasks:
    task_dir = SOURCE / task_id
    for method in METHODS:
        files = sorted(task_dir.glob(f"assignments-{method}-seed*.csv"))
        if len(files) != 5:
            raise RuntimeError(f"Expected five assignment files for {task_id}/{method}; found {len(files)}")
        for path in files:
            seed = int(path.stem.rsplit("seed", 1)[1])
            conditional_run_rows.append(
                {
                    "task_id": task_id,
                    "method": method,
                    "seed": seed,
                    "within_topic_language_nmi": within_topic_language_nmi(path),
                }
            )
write_csv(OUTPUT / "conditional-language-nmi-runs.csv", conditional_run_rows)

conditional_by_task: dict[tuple[str, str], list[float]] = defaultdict(list)
for row in conditional_run_rows:
    conditional_by_task[(str(row["task_id"]), str(row["method"]))].append(
        float(row["within_topic_language_nmi"])
    )
conditional_task_rows: list[dict[str, object]] = []
for (task_id, method), values in sorted(conditional_by_task.items()):
    conditional_task_rows.append(
        {
            "task_id": task_id,
            "method": method,
            "task_median_within_topic_language_nmi": float(np.median(values)),
        }
    )
write_csv(OUTPUT / "conditional-language-nmi-task-medians.csv", conditional_task_rows)

conditional_summary_rows: list[dict[str, object]] = []
task_conditional = {
    (str(row["task_id"]), str(row["method"])): float(row["task_median_within_topic_language_nmi"])
    for row in conditional_task_rows
}
for method in METHODS:
    values = [task_conditional[(task_id, method)] for task_id in complete_tasks]
    row: dict[str, object] = {
        "method": method,
        "tasks": len(values),
        "median_within_topic_language_nmi": float(np.median(values)),
    }
    if method != TARGET:
        differences = [
            task_conditional[(task_id, TARGET)] - task_conditional[(task_id, method)]
            for task_id in complete_tasks
        ]
        row["median_lba_minus_method"] = float(np.median(differences))
        row["lba_lower_wins"] = int(sum(value < 0 for value in differences))
        row["ties"] = int(sum(value == 0 for value in differences))
        row["lba_higher_losses"] = int(sum(value > 0 for value in differences))
    else:
        row["median_lba_minus_method"] = 0.0
        row["lba_lower_wins"] = 0
        row["ties"] = len(values)
        row["lba_higher_losses"] = 0
    conditional_summary_rows.append(row)
write_csv(OUTPUT / "conditional-language-nmi-summary.csv", conditional_summary_rows)

protocol = {
    "status": "post-lock reviewer-requested analysis; confirmatory outcomes unchanged",
    "source": str(SOURCE),
    "outputs": [
        "hierarchical-bootstrap.csv",
        "leave-one-factor-out.csv",
        "conditional-language-nmi-runs.csv",
        "conditional-language-nmi-task-medians.csv",
        "conditional-language-nmi-summary.csv",
    ],
    "bootstrap": {
        "replicates": BOOTSTRAPS,
        "rng_seed": RNG_SEED,
        "scheme": "resample 18 topic-count x language-count x prevalence cells, then resample two data-seed tasks within each sampled cell",
    },
    "conditional_language_metric": "topic-size-weighted arithmetic NMI(predicted cluster, language) computed separately within each gold topic; labels are evaluation-only",
}
with (OUTPUT / "protocol.json").open("w", encoding="utf-8") as stream:
    json.dump(protocol, stream, indent=2)

print(f"Wrote reviewer analyses to {OUTPUT.name}")

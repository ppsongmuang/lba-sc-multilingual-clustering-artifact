from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_masakha_suite import build_tasks


EXP_ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).with_name("run_masakha_experiment.py")
METHOD_LABELS = {
    "centered_embedding_kmeans_silhouette": "Centered silhouette",
    "signed_consensus_kmeans": "Signed K-means",
    "lba_sba_prototype_bees": "LBA-SBA",
}


def support_margin(audit: dict, rows: int) -> float:
    required_edges = max(10, math.ceil(0.05 * rows))
    ratios = [
        float(audit["anchor_count"]) / required_edges,
        float(audit["repulsion_count"]) / required_edges,
        float(audit["attraction_coverage"]) / 0.10,
        float(audit["repulsion_coverage"]) / 0.10,
    ]
    return min(ratios)


def run_forced(task: dict, output_root: Path, args: argparse.Namespace) -> str:
    task_root = output_root / task["task_id"]
    if (task_root / "runs.csv").exists():
        return task["task_id"]
    command = [
        sys.executable,
        str(RUNNER),
        "--languages",
        *task["languages"],
        "--topics",
        str(task["topic_count"]),
        "--per-topic-language",
        str(task["per_topic_language"]),
        "--data-seed",
        str(task["data_seed"]),
        "--seeds",
        *map(str, args.seeds),
        "--budget",
        str(args.budget),
        "--population",
        str(args.population),
        "--force-insufficient",
        "--diagnostic-core-only",
        "--output",
        str(task_root),
    ]
    print(f"Forced diagnostic: {task['task_id']}", flush=True)
    subprocess.run(command, check=True)
    return task["task_id"]


def assemble(
    tasks: list[dict], base_root: Path, output_root: Path, thresholds: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for task in tasks:
        base_task = base_root / task["task_id"]
        locked_status = "completed" if (base_task / "runs.csv").exists() else "abstained"
        source_task = base_task if locked_status == "completed" else output_root / task["task_id"]
        audit = json.loads((source_task / "anchors.json").read_text(encoding="utf-8"))
        dataset = json.loads((source_task / "dataset.json").read_text(encoding="utf-8"))
        margin = support_margin(audit, int(dataset["rows"]))
        runs = pd.read_csv(source_task / "runs.csv")
        medians = runs.groupby("method", as_index=False).median(numeric_only=True)
        for record in medians.to_dict("records"):
            method = str(record["method"])
            if method not in METHOD_LABELS:
                continue
            rows.append(
                {
                    "task_id": task["task_id"],
                    "language_group": task["task_id"].split("-")[1],
                    "topic_count": task["topic_count"],
                    "data_seed": task["data_seed"],
                    "locked_status": locked_status,
                    "support_margin": margin,
                    "positive_edges": audit["anchor_count"],
                    "negative_edges": audit["repulsion_count"],
                    "attraction_coverage": audit["attraction_coverage"],
                    "repulsion_coverage": audit["repulsion_coverage"],
                    "method": method,
                    "v_measure": record["v_measure"],
                    "ari": record["ari"],
                    "k_error": record["k_error"],
                    "language_nmi": record["language_nmi"],
                }
            )
    task_medians = pd.DataFrame(rows)
    curve_rows: list[dict] = []
    task_count = len(tasks)
    for threshold in thresholds:
        for method, label in METHOD_LABELS.items():
            subset = task_medians[
                (task_medians.method == method)
                & (task_medians.support_margin >= threshold)
            ]
            curve_rows.append(
                {
                    "support_threshold_multiplier": threshold,
                    "method": method,
                    "method_label": label,
                    "accepted_tasks": len(subset),
                    "manifest_tasks": task_count,
                    "coverage": len(subset) / task_count,
                    "median_topic_risk": 1.0 - subset.v_measure.median()
                    if len(subset)
                    else np.nan,
                    "median_v_measure": subset.v_measure.median(),
                    "median_ari": subset.ari.median(),
                    "median_k_error": subset.k_error.median(),
                    "median_language_nmi": subset.language_nmi.median(),
                }
            )
    return task_medians, pd.DataFrame(curve_rows)


def plot_curve(curve: pd.DataFrame, output_root: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for method, label in METHOD_LABELS.items():
        frame = curve[curve.method == method].sort_values("coverage")
        ax.plot(
            frame.coverage,
            frame.median_topic_risk,
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=label,
        )
        deployed = frame[np.isclose(frame.support_threshold_multiplier, 1.0)]
        if not deployed.empty:
            ax.scatter(
                deployed.coverage,
                deployed.median_topic_risk,
                s=62,
                facecolors="none",
                edgecolors="black",
                linewidths=1.1,
                zorder=4,
            )
    ax.set_xlabel("Task coverage")
    ax.set_ylabel("Median topic risk (1 - V-measure)")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.text(
        0.02,
        0.03,
        "Open circles: locked support threshold",
        transform=ax.transAxes,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_root / "coverage-risk.pdf", bbox_inches="tight")
    fig.savefig(output_root / "coverage-risk.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Post-lock MasakhaNEWS support-threshold coverage-risk audit"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--base-results",
        type=Path,
        default=EXP_ROOT / "results" / "masakha-journal-suite-v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXP_ROOT / "results" / "masakha-support-audit-v1",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    (args.output / "protocol.json").write_text(
        json.dumps(
            {
                "status": "post-lock exploratory coverage-risk audit",
                "purpose": (
                    "Evaluate the already locked support rule without changing it; "
                    "forced low-support outputs are diagnostic and not deployable."
                ),
                "base_results": str(args.base_results.resolve()),
                "seeds": args.seeds,
                "budget": args.budget,
                "population": args.population,
                "threshold_multipliers": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                "task_ids": [task["task_id"] for task in tasks],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pending = [
        task
        for task in tasks
        if not (args.base_results / task["task_id"] / "runs.csv").exists()
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = [executor.submit(run_forced, task, args.output, args) for task in pending]
        for future in concurrent.futures.as_completed(futures):
            print(f"Completed {future.result()}", flush=True)
    thresholds = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    task_medians, curve = assemble(tasks, args.base_results, args.output, thresholds)
    task_medians.to_csv(args.output / "task-medians.csv", index=False)
    curve.to_csv(args.output / "coverage-risk.csv", index=False)
    plot_curve(curve, args.output)
    deployed = curve[np.isclose(curve.support_threshold_multiplier, 1.0)]
    print(deployed.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

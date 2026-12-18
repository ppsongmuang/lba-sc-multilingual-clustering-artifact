from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiment import (
    EXP_ROOT,
    LBAPrototypeBees,
    anchor_audit,
    cluster_metrics,
    encode_texts,
    load_balanced_unaligned_sib200,
    mine_consensus_anchors,
    mine_consensus_repulsions,
    residualize_language_centroids,
    stable_key,
)
from run_sib_suite import build_tasks


PRIMARY = "intfloat/multilingual-e5-small"
SECONDARY = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PANEL_IDS = {
    "confirmatory-t3-l2-balanced-d3027",
    "confirmatory-t3-l8-longtail-d3028",
    "confirmatory-t5-l4-balanced-d3027",
    "confirmatory-t5-l8-longtail-d3028",
    "confirmatory-t7-l2-longtail-d3027",
    "confirmatory-t7-l8-longtail-d3028",
}


def prepare(task: dict, primary_model: str, secondary_model: str, batch_size: int):
    data = load_balanced_unaligned_sib200(
        task["languages"],
        12,
        task["data_seed"],
        task["topics"],
        task["language_counts"],
    )
    texts = data.text.astype(str).tolist()
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    key = stable_key(
        {"dataset": text_hash, "primary": primary_model, "secondary": secondary_model}
    )
    primary_prefix = "query: " if "e5" in primary_model.lower() else ""
    secondary_prefix = "query: " if "e5" in secondary_model.lower() else ""
    primary = encode_texts(
        texts, primary_model, primary_prefix, f"{key}-primary", batch_size
    )
    secondary = encode_texts(
        texts, secondary_model, secondary_prefix, f"{key}-secondary", batch_size
    )
    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    anchors = mine_consensus_anchors(primary, secondary, languages, 5, 0.25, 10, 60)
    repulsions = mine_consensus_repulsions(primary, secondary, languages, 20, 10, 60)
    return primary, residualize_language_centroids(primary, languages), languages, truth, anchors, repulsions


def run_search(
    x: np.ndarray,
    anchors: list[tuple[int, int]],
    repulsions: list[tuple[int, int]],
    true_k: int,
    seed: int,
    budget: int,
    population: int,
    **kwargs,
):
    search = LBAPrototypeBees(
        x,
        anchors,
        repulsions,
        kwargs.pop("k_min", 2),
        kwargs.pop("k_max", 28),
        seed,
        population,
        budget,
        3,
        **kwargs,
    )
    started = time.perf_counter()
    winner = search.run()
    return winner, time.perf_counter() - started, search.evaluations


def summarize(runs: pd.DataFrame, output: Path) -> None:
    task_medians = runs.groupby(["panel", "task_id", "method"], as_index=False).median(
        numeric_only=True
    )
    task_medians.to_csv(output / "task-medians.csv", index=False)
    summary = task_medians.groupby(["panel", "method"], as_index=False).agg(
        tasks=("task_id", "nunique"),
        v_measure_median=("v_measure", "median"),
        ari_median=("ari", "median"),
        k_error_median=("k_error", "median"),
        language_nmi_median=("language_nmi", "median"),
        stability_median=("stability_ari", "median"),
        runtime_median_seconds=("runtime_seconds", "median"),
    )
    summary.to_csv(output / "summary.csv", index=False)
    comparisons = []
    ablation = task_medians[task_medians.panel == "ablation"]
    for metric, direction in [("v_measure", 1.0), ("ari", 1.0), ("k_error", -1.0), ("language_nmi", -1.0)]:
        pivot = ablation.pivot(index="task_id", columns="method", values=metric)
        if "full" not in pivot:
            continue
        for method in sorted(column for column in pivot.columns if column != "full"):
            paired = pivot[["full", method]].dropna()
            benefit = direction * (paired["full"] - paired[method])
            comparisons.append(
                {
                    "panel": "ablation",
                    "metric": metric,
                    "reference": "full",
                    "comparator": method,
                    "tasks": len(paired),
                    "median_benefit": float(benefit.median()),
                    "wins": int((benefit > 1e-12).sum()),
                    "ties": int((benefit.abs() <= 1e-12).sum()),
                    "losses": int((benefit < -1e-12).sum()),
                }
            )
    encoder = task_medians[task_medians.panel == "encoder_order"]
    for metric, direction in [("v_measure", 1.0), ("ari", 1.0), ("k_error", -1.0), ("language_nmi", -1.0)]:
        pivot = encoder.pivot(index="task_id", columns="method", values=metric)
        required = ["e5_primary_minilm_graph", "minilm_primary_e5_graph"]
        if not all(method in pivot for method in required):
            continue
        paired = pivot[required].dropna()
        benefit = direction * (paired[required[0]] - paired[required[1]])
        comparisons.append(
            {
                "panel": "encoder_order",
                "metric": metric,
                "reference": required[0],
                "comparator": required[1],
                "tasks": len(paired),
                "median_benefit": float(benefit.median()),
                "wins": int((benefit > 1e-12).sum()),
                "ties": int((benefit.abs() <= 1e-12).sum()),
                "losses": int((benefit < -1e-12).sum()),
            }
        )
    pd.DataFrame(comparisons).to_csv(output / "paired-differences.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-lock ablation and encoder-order panel")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--output", type=Path, default=EXP_ROOT / "results" / "sensitivity-panel-v1"
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tasks = [task for task in build_tasks("confirmatory") if task["task_id"] in PANEL_IDS]
    if len(tasks) != len(PANEL_IDS):
        raise RuntimeError("The six predeclared sensitivity tasks were not found")
    (output / "config.json").write_text(
        json.dumps(
            {
                "status": "post-lock sensitivity; not confirmatory",
                "seeds": args.seeds,
                "budget": args.budget,
                "population": args.population,
                "task_ids": sorted(PANEL_IDS),
                "encoders": [PRIMARY, SECONDARY],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    checkpoint_path = output / "runs.checkpoint.csv"
    records: list[dict] = []
    if checkpoint_path.exists():
        records = pd.read_csv(checkpoint_path).to_dict("records")
        print(f"Resuming {len(records)} completed panel rows", flush=True)
    completed = {
        (str(row["panel"]), str(row["task_id"]), str(row["method"]), int(row["seed"]))
        for row in records
    }
    for task in tasks:
        print(f"Preparing {task['task_id']}", flush=True)
        raw, centered, languages, truth, anchors, repulsions = prepare(
            task, PRIMARY, SECONDARY, args.batch_size
        )
        audit = anchor_audit(anchors, repulsions, truth)
        if not audit["graph_sufficient"]:
            raise RuntimeError(f"Primary graph unexpectedly insufficient for {task['task_id']}")
        variants = [
            ("full", centered, anchors, repulsions, {}),
            ("no_residualization", raw, anchors, repulsions, {}),
            ("attraction_only", centered, anchors, [], {"use_negative": False}),
            ("repulsion_only", centered, [], repulsions, {"use_positive": False}),
            ("no_stability", centered, anchors, repulsions, {"use_stability": False}),
            ("no_split_merge", centered, anchors, repulsions, {"allow_k_moves": False}),
            ("uniform_recruitment", centered, anchors, repulsions, {"recruitment": "uniform"}),
            (
                "oracle_k",
                centered,
                anchors,
                repulsions,
                {"k_min": len(task["topics"]), "k_max": len(task["topics"])},
            ),
        ]
        for seed in args.seeds:
            for method, matrix, positive, negative, kwargs in variants:
                key = ("ablation", task["task_id"], method, seed)
                if key in completed:
                    continue
                winner, runtime, evaluations = run_search(
                    matrix,
                    positive,
                    negative,
                    len(task["topics"]),
                    seed,
                    args.budget,
                    args.population,
                    **kwargs,
                )
                record = {
                        "panel": "ablation",
                        "task_id": task["task_id"],
                        "method": method,
                        "seed": seed,
                        "runtime_seconds": runtime,
                        "objective_evaluations": evaluations,
                        **cluster_metrics(
                            winner.labels,
                            truth,
                            languages,
                            len(task["topics"]),
                            winner.stability,
                        ),
                        **audit,
                    }
                records.append(record)
                completed.add(key)
                pd.DataFrame(records).to_csv(checkpoint_path, index=False)

        print(f"Preparing swapped encoder order for {task['task_id']}", flush=True)
        _, swapped, swapped_languages, swapped_truth, swapped_a, swapped_r = prepare(
            task, SECONDARY, PRIMARY, args.batch_size
        )
        swapped_audit = anchor_audit(swapped_a, swapped_r, swapped_truth)
        if swapped_audit["graph_sufficient"]:
            for seed in args.seeds:
                key = ("encoder_order", task["task_id"], "minilm_primary_e5_graph", seed)
                if key in completed:
                    continue
                winner, runtime, evaluations = run_search(
                    swapped,
                    swapped_a,
                    swapped_r,
                    len(task["topics"]),
                    seed,
                    args.budget,
                    args.population,
                )
                record = {
                        "panel": "encoder_order",
                        "task_id": task["task_id"],
                        "method": "minilm_primary_e5_graph",
                        "seed": seed,
                        "runtime_seconds": runtime,
                        "objective_evaluations": evaluations,
                        **cluster_metrics(
                            winner.labels,
                            swapped_truth,
                            swapped_languages,
                            len(task["topics"]),
                            winner.stability,
                        ),
                        **swapped_audit,
                    }
                records.append(record)
                completed.add(key)
                pd.DataFrame(records).to_csv(checkpoint_path, index=False)
        for seed in args.seeds:
            key = ("encoder_order", task["task_id"], "e5_primary_minilm_graph", seed)
            if key in completed:
                continue
            source = next(
                row
                for row in records
                if row["task_id"] == task["task_id"]
                and row["panel"] == "ablation"
                and row["method"] == "full"
                and int(row["seed"]) == seed
            )
            records.append(
                {**source, "panel": "encoder_order", "method": "e5_primary_minilm_graph"}
            )
            completed.add(key)
        pd.DataFrame(records).to_csv(checkpoint_path, index=False)

    runs = pd.DataFrame(records)
    runs.to_csv(output / "runs.csv", index=False)
    summarize(runs, output)
    print(pd.read_csv(output / "summary.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

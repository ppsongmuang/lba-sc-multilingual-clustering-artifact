from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, HDBSCAN

from run_experiment import (
    EXP_ROOT,
    cluster_metrics,
    encode_texts,
    load_balanced_unaligned_sib200,
    residualize_language_centroids,
    safe_silhouette,
    stable_key,
)


def best_agglomerative(x: np.ndarray, k_min: int, k_max: int) -> tuple[np.ndarray, float]:
    best_labels = None
    best_score = -np.inf
    for k in range(k_min, min(k_max, len(x) - 1) + 1):
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(x)
        score = safe_silhouette(x, labels)
        if score > best_score:
            best_labels, best_score = labels, score
    if best_labels is None:
        raise RuntimeError("No valid agglomerative candidate")
    return best_labels, float(best_score)


def best_hdbscan(x: np.ndarray) -> tuple[np.ndarray, float]:
    sizes = sorted({5, 10, 20, max(5, int(round(0.05 * len(x))))})
    best_labels = None
    best_score = -np.inf
    for minimum_size in sizes:
        if minimum_size >= len(x):
            continue
        for minimum_samples in [None, 5]:
            labels = HDBSCAN(
                min_cluster_size=minimum_size,
                min_samples=minimum_samples,
                metric="euclidean",
                allow_single_cluster=False,
            ).fit_predict(x)
            score = safe_silhouette(x, labels)
            if score > best_score:
                best_labels, best_score = labels, score
    if best_labels is None:
        raise RuntimeError("No valid HDBSCAN candidate")
    return best_labels, float(best_score)


def run_task(task: dict, root: Path, batch_size: int) -> list[dict]:
    task_root = root / task["task_id"]
    output = task_root / "geometry-baselines.csv"
    if output.exists():
        return pd.read_csv(output).to_dict("records")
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
        {
            "dataset": text_hash,
            "primary": "intfloat/multilingual-e5-small",
            "secondary": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        }
    )
    primary = encode_texts(
        texts, "intfloat/multilingual-e5-small", "query: ", f"{key}-primary", batch_size
    )
    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    centered = residualize_language_centroids(primary, languages)
    records = []
    assignments = []
    for method, function in [
        ("agglomerative_cosine_silhouette", lambda: best_agglomerative(centered, 2, 28)),
        ("hdbscan_internal_selection", lambda: best_hdbscan(centered)),
    ]:
        started = time.perf_counter()
        labels, internal = function()
        runtime = time.perf_counter() - started
        records.append(
            {
                "task_id": task["task_id"],
                "method": method,
                "seed": 0,
                "silhouette": internal,
                "runtime_seconds": runtime,
                **cluster_metrics(labels, truth, languages, len(task["topics"]), None),
            }
        )
        assignments.append(
            pd.DataFrame(
                {
                    "index_id": data.index_id,
                    "language": languages,
                    "gold_topic": truth,
                    "predicted_cluster": labels,
                    "method": method,
                }
            )
        )
    pd.DataFrame(records).to_csv(output, index=False)
    pd.concat(assignments, ignore_index=True).to_csv(
        task_root / "assignments-geometry-baselines.csv", index=False
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic geometry baselines")
    parser.add_argument("suite", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    tasks = json.loads((args.suite / "task-manifest.json").read_text(encoding="utf-8"))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = {
            executor.submit(run_task, task, args.suite, args.batch_size): task["task_id"]
            for task in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            task_id = futures[future]
            rows.extend(future.result())
            print(f"Completed geometry baselines for {task_id}", flush=True)
    baseline_runs = pd.DataFrame(rows)
    baseline_runs.to_csv(args.suite / "geometry-baseline-runs.csv", index=False)
    primary = pd.read_csv(args.suite / "task-medians.csv")
    baseline_medians = baseline_runs.groupby(["task_id", "method"], as_index=False).median(
        numeric_only=True
    )
    extended = pd.concat([primary, baseline_medians], ignore_index=True, sort=False)
    extended.to_csv(args.suite / "task-medians-extended.csv", index=False)


if __name__ == "__main__":
    main()

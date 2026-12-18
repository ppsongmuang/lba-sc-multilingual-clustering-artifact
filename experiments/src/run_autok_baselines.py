"""B3: additional automatic-K baselines on cached centered embeddings.

Protocol: experiments/protocols/b3-autok-baselines-v1.json. Every method sees only
the language-centroid-residualized primary embedding of a task (the input of the
locked silhouette baseline) and selects K in [k_min, k_max] without labels.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

from replay_common import completed_tasks, load_task
from run_experiment import cluster_metrics

warnings.filterwarnings("ignore")


def kmeans_path(x, k_min, k_max, seed):
    fits = {}
    for k in range(k_min, min(k_max, len(x) - 1) + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        fits[k] = model
    return fits


def select_ch(x, fits):
    k = max(fits, key=lambda k: calinski_harabasz_score(x, fits[k].labels_))
    return fits[k].labels_


def select_db(x, fits):
    k = min(fits, key=lambda k: davies_bouldin_score(x, fits[k].labels_))
    return fits[k].labels_


def select_gap(x, fits, seed, references=10):
    """Tibshirani-Walther-Hastie gap statistic with PCA-aligned uniform references."""
    rng = np.random.default_rng(seed)
    centred = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    rotated = centred @ vt.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    refs = [rng.uniform(low, high, size=rotated.shape) @ vt for _ in range(references)]
    ks = sorted(fits)
    gaps, sks = [], []
    for k in ks:
        log_w = np.log(fits[k].inertia_)
        ref_logs = np.array(
            [np.log(KMeans(n_clusters=k, n_init=3, random_state=seed).fit(r).inertia_) for r in refs]
        )
        gaps.append(ref_logs.mean() - log_w)
        sks.append(ref_logs.std() * np.sqrt(1 + 1 / references))
    for index in range(len(ks) - 1):
        if gaps[index] >= gaps[index + 1] - sks[index + 1]:
            return fits[ks[index]].labels_
    return fits[ks[int(np.argmax(gaps))]].labels_


def select_bic(x, fits):
    """X-means (Pelleg-Moore) spherical-Gaussian BIC, maximized over the K-means path."""
    n, d = x.shape
    best_k, best = None, -np.inf
    for k, model in fits.items():
        if n <= k:
            continue
        variance = max(model.inertia_ / (d * (n - k)), 1e-12)
        counts = np.bincount(model.labels_, minlength=k)
        counts = counts[counts > 0]
        loglik = (
            float(np.sum(counts * np.log(counts / n)))
            - n * d / 2 * np.log(2 * np.pi * variance)
            - (n - k) * d / 2
        )
        params = k * (d + 1)
        bic = loglik - params / 2 * np.log(n)
        if bic > best:
            best_k, best = k, bic
    return fits[best_k].labels_


def select_dynmsc(x, k_min, k_max, seed):
    import kmedoids

    diss = np.clip(1.0 - x @ x.T, 0.0, 2.0)
    np.fill_diagonal(diss, 0.0)
    upper = min(k_max, len(x) - 1)
    result = kmedoids.dynmsc(diss, upper, minimum_k=k_min, random_state=seed)
    return np.asarray(result.labels, dtype=int)


def select_umap_hdbscan(x, seed):
    """BERTopic default pipeline: UMAP(15, 5, 0.0, cosine) + HDBSCAN(10, euclidean, eom)."""
    import hdbscan
    import umap

    reduced = umap.UMAP(
        n_neighbors=min(15, len(x) - 1), n_components=5, min_dist=0.0, metric="cosine",
        random_state=seed,
    ).fit_transform(x)
    labels = hdbscan.HDBSCAN(
        min_cluster_size=10, metric="euclidean", cluster_selection_method="eom"
    ).fit_predict(reduced)
    return np.asarray(labels, dtype=int)


def run_task(task_dir: str, seeds: list[int], out_csv: str) -> str:
    task = load_task(Path(task_dir))
    x = task.centered.astype(np.float64)
    k_min, k_max = task.config["k_min"], task.config["k_max"]
    rows = []
    for seed in seeds:
        started = time.perf_counter()
        fits = kmeans_path(x, k_min, k_max, seed)
        path_time = time.perf_counter() - started
        methods = {
            "calinski_harabasz_kmeans": lambda: select_ch(x, fits),
            "davies_bouldin_kmeans": lambda: select_db(x, fits),
            "gap_statistic_kmeans": lambda: select_gap(x, fits, seed),
            "xmeans_bic_kmeans": lambda: select_bic(x, fits),
            "dynmsc_kmedoids": lambda: select_dynmsc(x, k_min, k_max, seed),
            "umap_hdbscan_bertopic": lambda: select_umap_hdbscan(x, seed),
        }
        for name, fn in methods.items():
            started = time.perf_counter()
            try:
                labels = fn()
                error = ""
            except Exception as exc:  # recorded, never silently dropped
                labels, error = None, f"{type(exc).__name__}: {exc}"
            runtime = time.perf_counter() - started
            if name.endswith("_kmeans") and name != "dynmsc_kmedoids":
                runtime += path_time
            row = {"task_id": task.task_id, "seed": seed, "method": name, "runtime_seconds": runtime, "error": error}
            if labels is not None:
                row.update(cluster_metrics(labels, task.truth, task.languages, task.true_k))
                row["noise_fraction"] = float(np.mean(labels < 0))
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return task.task_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    per_task = args.output / "per-task"
    per_task.mkdir(parents=True, exist_ok=True)
    task_dirs = completed_tasks(args.suite)
    (args.output / "config.json").write_text(
        json.dumps({"protocol": "experiments/protocols/b3-autok-baselines-v1.json",
                    "suite": str(args.suite), "seeds": args.seeds,
                    "tasks": [p.name for p in task_dirs]}, indent=2),
        encoding="utf-8",
    )
    pending = [(str(p), args.seeds, str(per_task / f"{p.name}.csv"))
               for p in task_dirs if not (per_task / f"{p.name}.csv").exists()]
    print(f"{len(task_dirs)} tasks, {len(pending)} pending", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run_task, *p) for p in pending]):
            print("done", future.result(), flush=True)
    frames = [pd.read_csv(per_task / f"{p.name}.csv") for p in task_dirs]
    pd.concat(frames, ignore_index=True).to_csv(args.output / "baseline-runs.csv", index=False)


if __name__ == "__main__":
    main()

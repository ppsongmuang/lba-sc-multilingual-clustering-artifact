"""B4-B6 post-lock variants of LBA-SC (protocol b3-b6-postlock-v1).

B4: LEACE instead of centroid residualization; noisy language IDs.
B5: subsample-stability objective; single-encoder signed graph.
B6: scouts active (population 40); Lloyd-iteration-matched budgets vs matched evolution.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from replay_common import completed_tasks, load_task
from run_experiment import (
    LBAPrototypeBees,
    MatchedEvolutionarySearch,
    PrototypeCandidate,
    anchor_audit,
    cluster_metrics,
    kmeans_silhouette,
    mine_consensus_anchors,
    mine_consensus_repulsions,
    residualize_language_centroids,
    row_normalize,
    safe_silhouette,
    seed_everything,
)

GROUPS = {
    "B4": ["leace_lba", "leace_silhouette", "noisy05_lba", "noisy10_lba", "noisy20_lba"],
    "B5": ["subsample_stability_lba", "single_encoder_graph_lba"],
    "B6": ["evo_lloyd_counted", "scouts_lba", "bees_lloyd_matched", "scouts_lloyd_matched"],
}


class LloydCounting:
    """Counts Lloyd iterations; optional stop once ``lloyd_budget`` is spent."""

    lloyd_budget: int | None = None

    def _init_counter(self, lloyd_budget=None):
        self.lloyd_count = 0
        self.lloyd_budget = lloyd_budget

    @property
    def evaluations(self):
        if self.lloyd_budget is not None and self.lloyd_count >= self.lloyd_budget:
            return self.budget
        return self._evaluations

    @evaluations.setter
    def evaluations(self, value):
        self._evaluations = value

    def evaluate(self, centers):
        count = self._evaluations
        candidate = super().evaluate(centers)
        self._evaluations = count + 1
        return candidate

    def lloyd(self, centers, iterations=4):
        self.lloyd_count += iterations
        return super().lloyd(centers, iterations)

    def kmeans_centers(self, k, salt=0):
        random_state = (self.seed * 1009 + k * 9176 + salt * 37) % (2**31 - 1)
        model = KMeans(n_clusters=k, n_init=5, random_state=random_state, max_iter=200).fit(self.x)
        self.lloyd_count += 5 * int(model.n_iter_)
        return row_normalize(model.cluster_centers_).astype(np.float32)


class CountedBees(LloydCounting, LBAPrototypeBees):
    def __init__(self, *args, lloyd_budget=None, **kwargs):
        self._init_counter(lloyd_budget)
        super().__init__(*args, **kwargs)
        if lloyd_budget is not None:
            self.budget = 10**9


class CountedEvolution(LloydCounting, MatchedEvolutionarySearch):
    def __init__(self, *args, lloyd_budget=None, **kwargs):
        self._init_counter(lloyd_budget)
        super().__init__(*args, **kwargs)


class SubsampleStabilityBees(LBAPrototypeBees):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rng = np.random.default_rng(self.seed + 7919)
        n = len(self.x)
        self.subsamples = [rng.choice(n, size=int(0.8 * n), replace=False) for _ in range(3)]

    def evaluate(self, centers):
        centers = self.lloyd(centers)
        labels = self.assign(self.x, centers)
        semantic = 1.0 - safe_silhouette(self.x, labels)
        scores = []
        for subset in self.subsamples:
            xs, local = self.x[subset], centers.copy()
            for _ in range(2):
                sub_labels = self.assign(xs, local)
                local = row_normalize(
                    np.vstack(
                        [xs[sub_labels == c].mean(axis=0) if np.any(sub_labels == c) else local[c]
                         for c in range(len(local))]
                    )
                )
            scores.append(adjusted_rand_score(labels[subset], self.assign(xs, local)))
        stability = float(np.mean(scores))
        parts = []
        if self.anchors:
            parts.append(float(np.mean([labels[i] == labels[j] for i, j in self.anchors])))
        if self.repulsions:
            parts.append(float(np.mean([labels[i] != labels[j] for i, j in self.repulsions])))
        signed = float(np.mean(parts)) if parts else 0.0
        self.evaluations += 1
        return PrototypeCandidate(
            centers, (semantic, 1.0 - stability, 1.0 - signed, len(centers) / self.k_max), labels, stability
        )


def leace(primary, languages):
    import torch
    from concept_erasure import LeaceEraser

    values = sorted(set(languages))
    z = np.zeros((len(languages), len(values)), dtype=np.float32)
    for row, language in enumerate(languages):
        z[row, values.index(language)] = 1.0
    x = torch.from_numpy(primary.astype(np.float32))
    eraser = LeaceEraser.fit(x, torch.from_numpy(z))
    return row_normalize(eraser(x).numpy()).astype(np.float32)


def flip_languages(languages, rate, seed):
    rng = np.random.default_rng(int(1000 * rate) + seed)
    values = np.array(sorted(set(languages)))
    noisy = languages.copy()
    chosen = rng.choice(len(languages), size=int(round(rate * len(languages))), replace=False)
    for index in chosen:
        noisy[index] = rng.choice(values[values != languages[index]])
    return noisy


def mine_graph(task, view_a, view_b, languages):
    c = task.config
    anchors = mine_consensus_anchors(view_a, view_b, languages, c["anchor_r"], c["anchor_threshold"],
                                     c["anchor_max_degree"], c["anchor_pair_quota"])
    repulsions = mine_consensus_repulsions(view_a, view_b, languages, c["repulsion_r"],
                                           c["anchor_max_degree"], c["anchor_pair_quota"])
    return anchors, repulsions, anchor_audit(anchors, repulsions, task.truth)


def run_variant(task, variant, seed, lloyd_reference):
    c = task.config
    args = (c["k_min"], c["k_max"], seed, c["population"], c["budget"], c["perturbations"])
    x, anchors, repulsions = task.centered, task.anchors, task.repulsions
    info = {}
    if variant == "leace_silhouette":
        labels, _ = kmeans_silhouette(leace(task.primary, task.languages), c["k_min"], c["k_max"], seed)
        return labels, info
    if variant == "leace_lba":
        x = leace(task.primary, task.languages)
    elif variant.startswith("noisy"):
        rate = int(variant[5:7]) / 100
        noisy = flip_languages(task.languages, rate, seed)
        x = residualize_language_centroids(task.primary, noisy)
        anchors, repulsions, audit = mine_graph(task, task.primary, task.secondary, noisy)
        info.update({"anchor_precision": audit["anchor_precision"], "anchor_count": audit["anchor_count"],
                     "repulsion_count": audit["repulsion_count"]})
        if not audit["graph_sufficient"]:
            return None, {**info, "abstained": True}
    elif variant == "single_encoder_graph_lba":
        anchors, repulsions, audit = mine_graph(task, task.primary, task.primary, task.languages)
        info.update({"anchor_precision": audit["anchor_precision"], "anchor_count": audit["anchor_count"],
                     "repulsion_count": audit["repulsion_count"]})
        if not audit["graph_sufficient"]:
            return None, {**info, "abstained": True}
    if variant == "subsample_stability_lba":
        search = SubsampleStabilityBees(x, anchors, repulsions, *args)
    elif variant == "evo_lloyd_counted":
        search = CountedEvolution(x, anchors, repulsions, *args)
    elif variant == "scouts_lba":
        search = CountedBees(x, anchors, repulsions, c["k_min"], c["k_max"], seed, 40, c["budget"], c["perturbations"])
    elif variant == "bees_lloyd_matched":
        search = CountedBees(x, anchors, repulsions, *args, lloyd_budget=lloyd_reference)
    elif variant == "scouts_lloyd_matched":
        search = CountedBees(x, anchors, repulsions, c["k_min"], c["k_max"], seed, 40, c["budget"],
                             c["perturbations"], lloyd_budget=lloyd_reference)
    else:
        search = LBAPrototypeBees(x, anchors, repulsions, *args)
    winner = search.run()
    info["objective_evaluations"] = int(search._evaluations if hasattr(search, "_evaluations") else search.evaluations)
    if hasattr(search, "lloyd_count"):
        info["lloyd_iterations"] = int(search.lloyd_count)
    return winner.labels, info


def run_task(task_dir: str, variants: list[str], seeds: list[int], out_csv: str) -> str:
    task = load_task(Path(task_dir))
    rows = []
    for seed in seeds:
        seed_everything(seed)
        lloyd_reference = None
        for variant in variants:
            started = time.perf_counter()
            labels, info = run_variant(task, variant, seed, lloyd_reference)
            if variant == "evo_lloyd_counted":
                lloyd_reference = info.get("lloyd_iterations")
                ref = task.task_dir / f"assignments-matched_evolutionary-seed{seed}.csv"
                if ref.exists():
                    info["reproduces_locked"] = bool(
                        adjusted_rand_score(pd.read_csv(ref).predicted_cluster, labels) == 1.0)
            row = {"task_id": task.task_id, "seed": seed, "variant": variant,
                   "runtime_seconds": time.perf_counter() - started, "abstained": False, **info}
            if labels is not None:
                row.update(cluster_metrics(labels, task.truth, task.languages, task.true_k))
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return task.task_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    variants = GROUPS[args.group]
    per_task = args.output / "per-task"
    per_task.mkdir(parents=True, exist_ok=True)
    task_dirs = completed_tasks(args.suite)
    (args.output / "config.json").write_text(json.dumps(
        {"protocol": "experiments/protocols/b3-b6-postlock-v1.json", "group": args.group,
         "variants": variants, "suite": str(args.suite), "seeds": args.seeds,
         "tasks": [p.name for p in task_dirs]}, indent=2), encoding="utf-8")
    pending = [(str(p), variants, args.seeds, str(per_task / f"{p.name}.csv"))
               for p in task_dirs if not (per_task / f"{p.name}.csv").exists()]
    print(f"{len(task_dirs)} tasks, {len(pending)} pending", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run_task, *p) for p in pending]):
            print("done", future.result(), flush=True)
    pd.concat([pd.read_csv(per_task / f"{p.name}.csv") for p in task_dirs], ignore_index=True).to_csv(
        args.output / "variant-runs.csv", index=False)


if __name__ == "__main__":
    main()

"""B2: automatic-K selection-rule sensitivity on cached task inputs.

For every task and search seed this script regenerates the exact candidate sets of
the locked pipeline (the LBA-SC Pareto archive and the per-K signed-consensus
K-means candidates; both are deterministic given the seed and reproduce the locked
assignments), then applies every rule of ``selection_rules.rule_table`` to the
same candidates. Protocol: experiments/protocols/b2-selection-rule-v1.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from replay_common import EXP_ROOT, completed_tasks, load_task
from run_experiment import (
    LBAPrototypeBees,
    cluster_metrics,
    kmeans_silhouette,
    safe_silhouette,
    seed_everything,
)
from selection_rules import LOCKED_RULE, Cand, rule_table

SRC = Path(__file__).resolve().parent


def prepare_sib_development(root: Path, jobs: int) -> list[Path]:
    sys.path.insert(0, str(SRC))
    from run_sib_suite import build_tasks

    tasks = build_tasks("development")
    (root / "task-manifest.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    commands = []
    for task in tasks:
        out = root / task["task_id"]
        if (out / "prepared.json").exists() or (out / "abstention.json").exists():
            continue
        commands.append(
            [
                sys.executable,
                str(SRC / "run_experiment.py"),
                "--languages", *task["languages"],
                "--topics", *map(str, task["topics"]),
                "--language-counts", *map(str, task["language_counts"]),
                "--data-seed", str(task["data_seed"]),
                "--seeds", "0", "1", "2", "3", "4",
                "--budget", "400",
                "--population", "20",
                "--skip-retired-medoid",
                "--prepare-only",
                "--output", str(out),
            ]
        )
    _run_commands(commands, jobs)
    return sorted(p for p in root.iterdir() if (p / "prepared.json").exists())


def prepare_xglue_fresh(root: Path, jobs: int, data_seeds: list[int], protocol: str) -> list[Path]:
    profiles = {
        "l2-balanced": (["de", "ru"], [12, 12]),
        "l2-longtail": (["de", "ru"], [18, 6]),
        "l5-balanced": (["de", "en", "es", "fr", "ru"], [8, 8, 8, 8, 8]),
        "l5-longtail": (["de", "en", "es", "fr", "ru"], [12, 8, 5, 3, 2]),
    }
    tasks, commands = [], []
    for profile, (languages, counts) in profiles.items():
        for data_seed in data_seeds:
            task_id = f"xglue-{profile}-d{data_seed}"
            tasks.append(
                {
                    "task_id": task_id,
                    "profile": profile,
                    "languages": languages,
                    "language_counts": counts,
                    "data_seed": data_seed,
                    "topic_count": 10,
                    "prevalence": "longtail" if "longtail" in profile else "balanced",
                }
            )
            out = root / task_id
            if (out / "prepared.json").exists() or (out / "abstention.json").exists():
                continue
            commands.append(
                [
                    sys.executable,
                    str(SRC / "run_xglue_experiment.py"),
                    "--languages", *languages,
                    "--language-counts", *map(str, counts),
                    "--data-seed", str(data_seed),
                    "--protocol", protocol,
                    "--prepare-only",
                    "--output", str(out),
                ]
            )
    (root / "task-manifest.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    _run_commands(commands, jobs)
    return sorted(p for p in root.iterdir() if (p / "prepared.json").exists())


def _run_commands(commands: list[list[str]], jobs: int) -> None:
    def run(command):
        subprocess.run(command, check=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        list(pool.map(run, commands))


def _record(task, seed, family, rule, labels, extra=None):
    metrics = cluster_metrics(labels, task.truth, task.languages, task.true_k)
    return {
        "task_id": task.task_id,
        "seed": seed,
        "family": family,
        "rule": rule,
        **{key: metrics[key] for key in ("v_measure", "ari", "selected_k", "k_error", "language_nmi")},
        **(extra or {}),
    }


def signed_kmeans_candidates(task, seed: int) -> list[Cand]:
    x = task.centered
    cands = []
    for k in range(task.config["k_min"], min(task.config["k_max"], len(x) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
        positive = float(np.mean([labels[i] == labels[j] for i, j in task.anchors]))
        negative = float(np.mean([labels[i] != labels[j] for i, j in task.repulsions]))
        silhouette = safe_silhouette(x, labels)
        cands.append(Cand(k, labels, 1.0 - silhouette, 0.0, 1.0 - 0.5 * (positive + negative)))
    return cands


def bees_candidates(task, seed: int) -> list[Cand]:
    c = task.config
    search = LBAPrototypeBees(
        task.centered, task.anchors, task.repulsions, c["k_min"], c["k_max"], seed,
        c["population"], c["budget"], c["perturbations"],
    )
    search.run()
    return [
        Cand(len(a.centers), a.labels, a.objectives[0], a.objectives[1], a.objectives[2])
        for a in search.archive
    ]


def locked_reference(task_dir: Path, method: str, seed: int):
    path = task_dir / f"assignments-{method}-seed{seed}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).predicted_cluster.to_numpy()


def baseline_rows(task, seed: int) -> list[dict]:
    runs_path = task.task_dir / "runs.csv"
    names = ["centered_embedding_kmeans_silhouette", "centered_embedding_oracle_k"]
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        rows = []
        for name in names:
            hit = runs[(runs.method == name) & (runs.seed == seed)]
            if len(hit):
                r = hit.iloc[0]
                rows.append(
                    {
                        "task_id": task.task_id, "seed": seed, "family": "baseline", "rule": name,
                        "v_measure": r.v_measure, "ari": r.ari, "selected_k": r.selected_k,
                        "k_error": r.k_error, "language_nmi": r.language_nmi,
                    }
                )
        if len(rows) == 2:
            return rows
    c = task.config
    labels, _ = kmeans_silhouette(task.centered, c["k_min"], c["k_max"], seed)
    oracle = KMeans(n_clusters=task.true_k, n_init=30, random_state=seed).fit_predict(task.centered)
    return [
        _record(task, seed, "baseline", names[0], labels),
        _record(task, seed, "baseline", names[1], oracle),
    ]


def replay_task(task_dir: str, seeds: list[int], out_csv: str) -> str:
    task = load_task(Path(task_dir))
    rules = rule_table()
    rows: list[dict] = []
    started = time.perf_counter()
    for seed in seeds:
        seed_everything(seed)
        rows.extend(baseline_rows(task, seed))
        for family, builder, locked_method in (
            ("signed_kmeans", signed_kmeans_candidates, "signed_consensus_kmeans"),
            ("lba_sc", bees_candidates, "lba_sba_prototype_bees"),
        ):
            cands = builder(task, seed)
            reference = locked_reference(task.task_dir, locked_method, seed)
            for name, rule in rules.items():
                chosen = rule(cands, task.anchors, task.repulsions)
                extra = {"archive_size": len(cands)}
                if name == LOCKED_RULE and reference is not None:
                    extra["reproduces_locked"] = bool(adjusted_rand_score(reference, chosen.labels) == 1.0)
                rows.append(_record(task, seed, family, name, chosen.labels, extra))
    frame = pd.DataFrame(rows)
    frame["replay_seconds_task"] = time.perf_counter() - started
    frame.to_csv(out_csv, index=False)
    return task.task_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="Directory of completed task folders")
    parser.add_argument("--prepare", choices=["sib-development", "xglue-fresh"])
    parser.add_argument("--xglue-data-seeds", nargs="+", type=int, default=[6027, 6028])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tasks").mkdir(exist_ok=True) if args.prepare else None
    if args.prepare == "sib-development":
        task_dirs = prepare_sib_development(args.output / "tasks", args.jobs)
        manifest = args.output / "tasks" / "task-manifest.json"
    elif args.prepare == "xglue-fresh":
        task_dirs = prepare_xglue_fresh(
            args.output / "tasks", args.jobs, args.xglue_data_seeds, "b2-selection-rule-v1.json"
        )
        manifest = args.output / "tasks" / "task-manifest.json"
    else:
        task_dirs = completed_tasks(args.suite)
        manifest = args.suite / "task-manifest.json"
    (args.output / "config.json").write_text(
        json.dumps(
            {
                "protocol": "experiments/protocols/b2-selection-rule-v1.json",
                "source_suite": str(args.suite) if args.suite else None,
                "prepare": args.prepare,
                "task_manifest": str(manifest),
                "tasks": [p.name for p in task_dirs],
                "seeds": args.seeds,
                "rules": list(rule_table()),
                "locked_rule": LOCKED_RULE,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    per_task = args.output / "per-task"
    per_task.mkdir(exist_ok=True)
    pending = [
        (str(p), args.seeds, str(per_task / f"{p.name}.csv"))
        for p in task_dirs
        if not (per_task / f"{p.name}.csv").exists()
    ]
    print(f"{len(task_dirs)} tasks, {len(pending)} pending", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(replay_task, *item) for item in pending]
        for future in concurrent.futures.as_completed(futures):
            print("done", future.result(), flush=True)
    frames = [pd.read_csv(per_task / f"{p.name}.csv") for p in task_dirs if (per_task / f"{p.name}.csv").exists()]
    pd.concat(frames, ignore_index=True).to_csv(args.output / "rule-runs.csv", index=False)


if __name__ == "__main__":
    main()

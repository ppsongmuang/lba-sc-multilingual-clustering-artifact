from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).with_name("run_experiment.py")
TOPIC_SETS = {
    "t3": [0, 2, 3],
    "t5": [0, 1, 2, 3, 4],
    "t7": list(range(7)),
}
LANGUAGE_POOLS = {
    "development": {
        "l2": ["eng_Latn", "fra_Latn"],
        "l4": ["eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn"],
    },
    "confirmatory": {
        "l2": ["tha_Thai", "jpn_Jpan"],
        "l4": ["tha_Thai", "vie_Latn", "ind_Latn", "arb_Arab"],
        "l8": [
            "tha_Thai",
            "vie_Latn",
            "ind_Latn",
            "arb_Arab",
            "swh_Latn",
            "jpn_Jpan",
            "tur_Latn",
            "rus_Cyrl",
        ],
    },
    # B1 (protocol b1-heldout-replication-v1): no language that ever entered
    # development (eng, fra, deu, spa, tha, ind, vie) is used.
    "replication": {
        "l2": ["hin_Deva", "kor_Hang"],
        "l4": ["hin_Deva", "kor_Hang", "amh_Ethi", "arb_Arab"],
        "l8": [
            "hin_Deva",
            "kor_Hang",
            "amh_Ethi",
            "arb_Arab",
            "jpn_Jpan",
            "swh_Latn",
            "tur_Latn",
            "rus_Cyrl",
        ],
    },
}
DATA_SEEDS = {
    "development": [2027, 2028],
    "confirmatory": [3027, 3028],
    "replication": [7027, 7028],
}


def counts_for(language_count: int, prevalence: str) -> list[int]:
    if prevalence == "balanced":
        return [12] * language_count
    templates = {
        2: [20, 6],
        4: [24, 12, 6, 3],
        8: [28, 18, 12, 8, 6, 4, 3, 2],
    }
    return templates[language_count]


def build_tasks(phase: str) -> list[dict]:
    tasks = []
    data_seeds = DATA_SEEDS[phase]
    for topic_name, topics in TOPIC_SETS.items():
        for language_name, languages in LANGUAGE_POOLS[phase].items():
            for prevalence in ["balanced", "longtail"]:
                for data_seed in data_seeds:
                    language_counts = counts_for(len(languages), prevalence)
                    # The rarest SIB-200 topic has only 83 source IDs shared by
                    # all eight held-out languages, so 12 x 8 disjoint rows are
                    # infeasible only for the seven-topic/eight-language cell.
                    if len(topics) == 7 and len(languages) == 8 and prevalence == "balanced":
                        language_counts = [10] * len(languages)
                    task_id = f"{phase}-{topic_name}-{language_name}-{prevalence}-d{data_seed}"
                    tasks.append(
                        {
                            "task_id": task_id,
                            "phase": phase,
                            "topics": topics,
                            "languages": languages,
                            "prevalence": prevalence,
                            "language_counts": language_counts,
                            "data_seed": data_seed,
                        }
                    )
    return tasks


def aggregate(root: Path, tasks: list[dict]) -> None:
    frames = []
    status_rows = []
    for task in tasks:
        task_root = root / task["task_id"]
        path = task_root / "runs.csv"
        abstention_path = task_root / "abstention.json"
        status = "completed" if path.exists() else "abstained" if abstention_path.exists() else "pending"
        status_row = {
            "task_id": task["task_id"],
            "phase": task["phase"],
            "topic_count": len(task["topics"]),
            "language_count": len(task["languages"]),
            "prevalence": task["prevalence"],
            "data_seed": task["data_seed"],
            "status": status,
        }
        if abstention_path.exists():
            status_row.update(json.loads(abstention_path.read_text(encoding="utf-8")))
        status_rows.append(status_row)
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        for key in ["task_id", "phase", "prevalence", "data_seed"]:
            frame[key] = task[key]
        frame["topic_count"] = len(task["topics"])
        frame["language_count"] = len(task["languages"])
        frames.append(frame)
    pd.DataFrame(status_rows).to_csv(root / "task-status.csv", index=False)
    if not frames:
        return
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(root / "suite-runs.csv", index=False)
    task_medians = (
        runs.groupby(["task_id", "method"], as_index=False)
        .median(numeric_only=True)
    )
    task_medians.to_csv(root / "task-medians.csv", index=False)
    summary = (
        task_medians.groupby("method", as_index=False)
        .agg(
            tasks=("task_id", "nunique"),
            v_measure_median=("v_measure", "median"),
            ari_median=("ari", "median"),
            k_error_median=("k_error", "median"),
            language_nmi_median=("language_nmi", "median"),
            runtime_median_seconds=("runtime_seconds", "median"),
        )
    )
    summary["manifest_tasks"] = len(tasks)
    summary["completed_tasks"] = sum(row["status"] == "completed" for row in status_rows)
    summary["abstained_tasks"] = sum(row["status"] == "abstained" for row in status_rows)
    summary.to_csv(root / "suite-summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the locked multi-task SIB-200 suite")
    parser.add_argument("--phase", choices=sorted(LANGUAGE_POOLS), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Run only the first N tasks for a smoke test")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.output or EXP_ROOT / "results" / f"sib-suite-{args.phase}"
    root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(args.phase)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    (root / "task-manifest.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.manifest_only:
        print(f"Wrote {len(tasks)} tasks to {root / 'task-manifest.json'}")
        return

    pending: list[tuple[int, dict, list[str]]] = []
    for position, task in enumerate(tasks, start=1):
        task_root = root / task["task_id"]
        if (task_root / "runs.csv").exists():
            print(f"[{position}/{len(tasks)}] Reusing {task['task_id']}", flush=True)
            continue
        command = [
            sys.executable,
            str(RUNNER),
            "--languages",
            *task["languages"],
            "--topics",
            *map(str, task["topics"]),
            "--language-counts",
            *map(str, task["language_counts"]),
            "--data-seed",
            str(task["data_seed"]),
            "--seeds",
            *map(str, args.seeds),
            "--budget",
            str(args.budget),
            "--population",
            str(args.population),
            "--skip-retired-medoid",
            "--output",
            str(task_root),
        ]
        pending.append((position, task, command))

    def run_task(item: tuple[int, dict, list[str]]) -> str:
        position, task, command = item
        print(f"[{position}/{len(tasks)}] Running {task['task_id']}", flush=True)
        subprocess.run(command, check=True)
        return task["task_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = {executor.submit(run_task, item): item for item in pending}
        for future in concurrent.futures.as_completed(futures):
            task_id = future.result()
            print(f"Completed {task_id}", flush=True)
            aggregate(root, tasks)
    aggregate(root, tasks)


if __name__ == "__main__":
    main()

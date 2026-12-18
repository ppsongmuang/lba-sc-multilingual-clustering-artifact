from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).with_name("run_masakha_experiment.py")
LANGUAGE_GROUPS = {
    "alr": {"languages": ["amh", "lin", "run"], "topics": [3, 4]},
    "ps": {"languages": ["pcm", "sna"], "topics": [3, 4]},
    # Post-lock robustness groups retained regardless of outcome. The Igbo--
    # Oromo--Luganda intersection has only three common labels.
    "iol": {"languages": ["ibo", "orm", "lug"], "topics": [3]},
    "ytx": {"languages": ["yor", "tir", "xho"], "topics": [3, 4]},
}


def build_tasks() -> list[dict]:
    tasks = []
    for group_name, specification in LANGUAGE_GROUPS.items():
        languages = specification["languages"]
        for topic_count in specification["topics"]:
            for data_seed in [4027, 4028]:
                tasks.append(
                    {
                        "task_id": f"masakha-{group_name}-t{topic_count}-d{data_seed}",
                        "languages": languages,
                        "topic_count": topic_count,
                        "per_topic_language": 8,
                        "data_seed": data_seed,
                    }
                )
    return tasks


def aggregate(root: Path, tasks: list[dict]) -> None:
    frames = []
    status_rows = []
    for task in tasks:
        task_root = root / task["task_id"]
        run_path = task_root / "runs.csv"
        abstention_path = task_root / "abstention.json"
        status = "completed" if run_path.exists() else "abstained" if abstention_path.exists() else "pending"
        status_row = {**task, "languages": ",".join(task["languages"]), "status": status}
        if abstention_path.exists():
            status_row.update(json.loads(abstention_path.read_text(encoding="utf-8")))
        status_rows.append(status_row)
        if not run_path.exists():
            continue
        frame = pd.read_csv(run_path)
        frame["task_id"] = task["task_id"]
        frame["language_group"] = task["task_id"].split("-")[1]
        frame["topic_count"] = task["topic_count"]
        frame["data_seed"] = task["data_seed"]
        frames.append(frame)
    pd.DataFrame(status_rows).to_csv(root / "task-status.csv", index=False)
    if not frames:
        return
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(root / "suite-runs.csv", index=False)
    medians = runs.groupby(["task_id", "method"], as_index=False).median(numeric_only=True)
    medians.to_csv(root / "task-medians.csv", index=False)
    summary = medians.groupby("method", as_index=False).agg(
        tasks=("task_id", "nunique"),
        v_measure_median=("v_measure", "median"),
        ari_median=("ari", "median"),
        k_error_median=("k_error", "median"),
        language_nmi_median=("language_nmi", "median"),
        runtime_median_seconds=("runtime_seconds", "median"),
    )
    summary["manifest_tasks"] = len(tasks)
    summary["completed_tasks"] = sum(row["status"] == "completed" for row in status_rows)
    summary["abstained_tasks"] = sum(row["status"] == "abstained" for row in status_rows)
    summary.to_csv(root / "suite-summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run locked MasakhaNEWS transfer tasks")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=EXP_ROOT / "results" / "masakha-suite")
    args = parser.parse_args()

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    (root / "task-manifest.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pending = []
    for position, task in enumerate(tasks, start=1):
        task_root = root / task["task_id"]
        if (task_root / "runs.csv").exists() or (task_root / "abstention.json").exists():
            continue
        command = [
            sys.executable,
            str(RUNNER),
            "--languages", *task["languages"],
            "--topics", str(task["topic_count"]),
            "--per-topic-language", str(task["per_topic_language"]),
            "--data-seed", str(task["data_seed"]),
            "--seeds", *map(str, args.seeds),
            "--budget", str(args.budget),
            "--population", str(args.population),
            "--output", str(task_root),
        ]
        pending.append((position, task["task_id"], command))

    def run_task(item: tuple[int, str, list[str]]) -> str:
        position, task_id, command = item
        print(f"[{position}/{len(tasks)}] Running {task_id}", flush=True)
        subprocess.run(command, check=True)
        return task_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        futures = {executor.submit(run_task, item): item for item in pending}
        for future in concurrent.futures.as_completed(futures):
            print(f"Completed {future.result()}", flush=True)
            aggregate(root, tasks)
    aggregate(root, tasks)


if __name__ == "__main__":
    main()

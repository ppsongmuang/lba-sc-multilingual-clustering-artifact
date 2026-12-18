from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).with_name("run_xglue_experiment.py")


def build_tasks() -> list[dict[str, object]]:
    profiles = {
        "l2-balanced": (["de", "ru"], [12, 12]),
        "l2-longtail": (["de", "ru"], [18, 6]),
        "l5-balanced": (["de", "en", "es", "fr", "ru"], [8, 8, 8, 8, 8]),
        "l5-longtail": (["de", "en", "es", "fr", "ru"], [12, 8, 5, 3, 2]),
    }
    tasks: list[dict[str, object]] = []
    for profile, (languages, counts) in profiles.items():
        for data_seed in [5027, 5028]:
            tasks.append(
                {
                    "task_id": f"xglue-{profile}-d{data_seed}",
                    "profile": profile,
                    "languages": languages,
                    "language_counts": counts,
                    "data_seed": data_seed,
                    "topic_count": 10,
                }
            )
    return tasks


def aggregate(root: Path, tasks: list[dict[str, object]]) -> None:
    frames: list[pd.DataFrame] = []
    status_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    for task in tasks:
        task_root = root / str(task["task_id"])
        run_path = task_root / "runs.csv"
        abstention_path = task_root / "abstention.json"
        status = (
            "completed"
            if run_path.exists()
            else "abstained"
            if abstention_path.exists()
            else "pending"
        )
        row = {
            **task,
            "languages": ",".join(task["languages"]),
            "language_counts": ",".join(map(str, task["language_counts"])),
            "status": status,
        }
        if abstention_path.exists():
            row.update(json.loads(abstention_path.read_text(encoding="utf-8")))
        status_rows.append(row)
        timing_path = task_root / "stage-timings.json"
        if timing_path.exists():
            timing_rows.append(
                {"task_id": task["task_id"], **json.loads(timing_path.read_text(encoding="utf-8"))}
            )
        if run_path.exists():
            frame = pd.read_csv(run_path)
            frame["task_id"] = task["task_id"]
            frame["profile"] = task["profile"]
            frame["language_count"] = len(task["languages"])
            frame["prevalence"] = (
                "longtail" if "longtail" in str(task["profile"]) else "balanced"
            )
            frame["topic_count"] = 10
            frame["data_seed"] = task["data_seed"]
            frames.append(frame)
    pd.DataFrame(status_rows).to_csv(root / "task-status.csv", index=False)
    if timing_rows:
        pd.DataFrame(timing_rows).to_csv(root / "stage-timings.csv", index=False)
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
        selected_k_median=("selected_k", "median"),
        language_nmi_median=("language_nmi", "median"),
        within_topic_language_nmi_median=("within_topic_language_nmi", "median"),
        runtime_median_seconds=("runtime_seconds", "median"),
    )
    summary["manifest_tasks"] = len(tasks)
    summary["completed_tasks"] = sum(row["status"] == "completed" for row in status_rows)
    summary["abstained_tasks"] = sum(row["status"] == "abstained" for row in status_rows)
    summary.to_csv(root / "suite-summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run locked XGLUE NC prospective tasks")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--output", type=Path, default=EXP_ROOT / "results" / "xglue-prospective-v1"
    )
    args = parser.parse_args()

    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    (root / "task-manifest.json").write_text(
        json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pending: list[tuple[int, str, list[str]]] = []
    for position, task in enumerate(tasks, start=1):
        task_root = root / str(task["task_id"])
        if (task_root / "runs.csv").exists() or (task_root / "abstention.json").exists():
            continue
        command = [
            sys.executable,
            str(RUNNER),
            "--languages",
            *task["languages"],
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
            "--output",
            str(task_root),
        ]
        pending.append((position, str(task["task_id"]), command))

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

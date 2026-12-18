"""Shared helpers for post-lock replays on cached embeddings.

A completed task folder (config.json, dataset.json, manifest.csv, anchors.json)
fully determines the inputs of the locked pipeline: the embedding cache key is a
hash of the exact text sequence and encoder names, the manifest row order equals
the embedding row order, and anchors.json stores the signed graph that the run
used. Gold labels are read from the manifest only for evaluation.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiment import (
    EXP_ROOT,
    TOPIC_NAMES,
    residualize_language_centroids,
    stable_key,
)


DEFAULT_PRIMARY = "intfloat/multilingual-e5-small"
DEFAULT_SECONDARY = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class TaskData:
    task_id: str
    task_dir: Path
    config: dict
    primary: np.ndarray
    secondary: np.ndarray
    centered: np.ndarray
    languages: np.ndarray
    truth: np.ndarray
    anchors: list[tuple[int, int]]
    repulsions: list[tuple[int, int]]
    true_k: int
    factors: dict = field(default_factory=dict)


def _label_column(manifest: pd.DataFrame) -> np.ndarray:
    if "label" in manifest.columns:
        return manifest["label"].to_numpy(dtype=int)
    raise ValueError("manifest.csv has no label column")


def embedding_paths(task_dir: Path) -> tuple[Path, Path]:
    config = json.loads((task_dir / "config.json").read_text(encoding="utf-8"))
    dataset = json.loads((task_dir / "dataset.json").read_text(encoding="utf-8"))
    key = stable_key(
        {
            "dataset": dataset["text_sha256"],
            "primary": config.get("primary_model", DEFAULT_PRIMARY),
            "secondary": config.get("secondary_model", DEFAULT_SECONDARY),
        }
    )
    root = EXP_ROOT / "cache" / "embeddings"
    return root / f"{key}-primary.npz", root / f"{key}-secondary.npz"


def load_task(task_dir: Path, factors: dict | None = None) -> TaskData:
    task_dir = Path(task_dir)
    config = json.loads((task_dir / "config.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(task_dir / "manifest.csv")
    primary_path, secondary_path = embedding_paths(task_dir)
    if not primary_path.exists() or not secondary_path.exists():
        raise FileNotFoundError(f"Embedding cache missing for {task_dir.name}: {primary_path.name}")
    primary = np.load(primary_path)["embeddings"]
    secondary = np.load(secondary_path)["embeddings"]
    if len(primary) != len(manifest):
        raise ValueError(f"{task_dir.name}: cache rows {len(primary)} != manifest rows {len(manifest)}")
    languages = manifest["language"].astype(str).to_numpy()
    truth = _label_column(manifest)
    graph = json.loads((task_dir / "anchors.json").read_text(encoding="utf-8"))
    anchors = [tuple(map(int, pair)) for pair in graph["positive_edges"]]
    repulsions = [tuple(map(int, pair)) for pair in graph["negative_edges"]]
    centered = residualize_language_centroids(primary, languages)
    return TaskData(
        task_id=task_dir.name,
        task_dir=task_dir,
        config=config,
        primary=primary,
        secondary=secondary,
        centered=centered,
        languages=languages,
        truth=truth,
        anchors=anchors,
        repulsions=repulsions,
        true_k=int(len(np.unique(truth))),
        factors=factors or {},
    )


def completed_tasks(suite_dir: Path) -> list[Path]:
    suite_dir = Path(suite_dir)
    return sorted(
        path for path in suite_dir.iterdir() if path.is_dir() and (path / "runs.csv").exists()
    )


def suite_factors(suite_dir: Path) -> dict[str, dict]:
    """Factorial cell of each task (used by the hierarchical bootstrap)."""
    manifest_path = Path(suite_dir) / "task-manifest.json"
    if not manifest_path.exists():
        return {}
    tasks = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {}
    for task in tasks:
        topics = task.get("topics", task.get("topic_count"))
        topic_count = len(topics) if isinstance(topics, list) else int(topics)
        languages = task["languages"]
        if isinstance(languages, str):
            languages = languages.split(",")
        prevalence = task.get("prevalence") or (
            "longtail" if "longtail" in str(task.get("profile", task["task_id"])) else "balanced"
        )
        result[task["task_id"]] = {
            "topic_count": topic_count,
            "language_count": len(languages),
            "prevalence": prevalence,
            "data_seed": int(task.get("data_seed", 0)),
        }
    return result


def limit_threads(count: int = 2) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, str(count))


__all__ = [
    "EXP_ROOT",
    "TOPIC_NAMES",
    "TaskData",
    "completed_tasks",
    "embedding_paths",
    "limit_threads",
    "load_task",
    "suite_factors",
]

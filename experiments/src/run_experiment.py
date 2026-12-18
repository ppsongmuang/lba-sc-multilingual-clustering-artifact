from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EXP_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = Path(os.environ.get("LBA_PACKAGES", str(EXP_ROOT / "_packages")))
if LOCAL_PACKAGES.exists():
    sys.path.insert(0, str(LOCAL_PACKAGES))
os.environ.setdefault("HF_HOME", str(EXP_ROOT / "cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(EXP_ROOT / "cache" / "matplotlib"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from datasets import concatenate_datasets, load_dataset
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer


DEFAULT_LANGUAGES = ["eng_Latn", "tha_Thai", "ind_Latn", "vie_Latn"]
TOPIC_NAMES = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def row_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def residualize_language_centroids(x: np.ndarray, languages: np.ndarray) -> np.ndarray:
    """Remove only the observed per-language mean offset; uses no topic labels."""
    global_mean = x.mean(axis=0)
    corrected = np.vstack(
        [x[i] - x[languages == languages[i]].mean(axis=0) + global_mean for i in range(len(x))]
    )
    return row_normalize(corrected).astype(np.float32)


def stable_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_balanced_unaligned_sib200(
    languages: list[str],
    per_topic_language: int,
    seed: int,
    topics: list[int] | None = None,
    language_counts: list[int] | None = None,
) -> pd.DataFrame:
    """Create a multilingual pool with disjoint source IDs across languages."""
    if language_counts is None:
        language_counts = [per_topic_language] * len(languages)
    if len(language_counts) != len(languages) or min(language_counts) < 1:
        raise ValueError("language_counts must provide one positive count per language")
    frames: dict[str, pd.DataFrame] = {}
    for language in languages:
        dataset = load_dataset(
            "Davlan/sib200",
            language,
            cache_dir=str(EXP_ROOT / "cache" / "datasets"),
        )
        joined = concatenate_datasets([dataset[name] for name in dataset.keys()])
        frame = joined.to_pandas().copy()
        if "label" not in frame.columns and "category" in frame.columns:
            topic_to_id = {name: index for index, name in enumerate(TOPIC_NAMES)}
            frame["label"] = frame["category"].map(topic_to_id)
            if frame["label"].isna().any():
                unknown = sorted(frame.loc[frame["label"].isna(), "category"].unique())
                raise ValueError(f"Unknown SIB-200 categories: {unknown}")
            frame["label"] = frame["label"].astype(int)
        frame = frame[["text", "label", "index_id"]].copy()
        frame["language"] = language
        frames[language] = frame.drop_duplicates("index_id")

    common_ids = set.intersection(*(set(frame.index_id) for frame in frames.values()))
    reference = frames[languages[0]].set_index("index_id")
    rng = np.random.default_rng(seed)
    selected: list[pd.DataFrame] = []
    available_topics = sorted(int(value) for value in reference.loc[list(common_ids), "label"].unique())
    selected_topics = available_topics if topics is None else topics
    unknown_topics = sorted(set(selected_topics) - set(available_topics))
    if unknown_topics:
        raise ValueError(f"Topics are unavailable in SIB-200: {unknown_topics}")
    for topic in selected_topics:
        topic_ids = np.array(
            [idx for idx in common_ids if int(reference.loc[idx, "label"]) == int(topic)]
        )
        rng.shuffle(topic_ids)
        required = sum(language_counts)
        if len(topic_ids) < required:
            raise ValueError(
                f"Topic {topic} has {len(topic_ids)} common IDs; {required} required."
            )
        start = 0
        for language, language_count in zip(languages, language_counts):
            ids = topic_ids[start : start + language_count]
            start += language_count
            part = frames[language].set_index("index_id").loc[ids].reset_index()
            selected.append(part)
    result = pd.concat(selected, ignore_index=True)
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert not result.index_id.duplicated().any(), "Source IDs must be disjoint across languages"
    return result


def encode_texts(
    texts: list[str], model_name: str, prefix: str, cache_tag: str, batch_size: int
) -> np.ndarray:
    cache_path = EXP_ROOT / "cache" / "embeddings" / f"{cache_tag}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path)["embeddings"]
    model = SentenceTransformer(model_name, device="cpu", cache_folder=str(EXP_ROOT / "cache" / "models"))
    inputs = [prefix + text for text in texts]
    embeddings = model.encode(
        inputs,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    np.savez_compressed(cache_path, embeddings=embeddings)
    return embeddings


def top_cross_language_neighbors(
    embeddings: np.ndarray, languages: np.ndarray, r: int
) -> list[set[int]]:
    similarities = embeddings @ embeddings.T
    neighbors: list[set[int]] = []
    for i in range(len(embeddings)):
        valid = np.flatnonzero(languages != languages[i])
        order = valid[np.argsort(similarities[i, valid])[-r:]]
        neighbors.append(set(int(value) for value in order))
    return neighbors


def bottom_cross_language_neighbors(
    embeddings: np.ndarray, languages: np.ndarray, r: int
) -> list[set[int]]:
    similarities = embeddings @ embeddings.T
    neighbors: list[set[int]] = []
    for i in range(len(embeddings)):
        valid = np.flatnonzero(languages != languages[i])
        order = valid[np.argsort(similarities[i, valid])[:r]]
        neighbors.append(set(int(value) for value in order))
    return neighbors


def mine_consensus_anchors(
    primary: np.ndarray,
    secondary: np.ndarray,
    languages: np.ndarray,
    r: int,
    threshold: float,
    max_degree: int,
    pair_quota: int,
) -> list[tuple[int, int]]:
    p_neighbors = top_cross_language_neighbors(primary, languages, r)
    s_neighbors = top_cross_language_neighbors(secondary, languages, r)
    p_sim = primary @ primary.T
    s_sim = secondary @ secondary.T
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(primary)):
        agreed = p_neighbors[i].intersection(s_neighbors[i])
        for j in agreed:
            if j <= i or i not in p_neighbors[j] or i not in s_neighbors[j]:
                continue
            score = float(min(p_sim[i, j], s_sim[i, j]))
            if score >= threshold:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)
    degrees = np.zeros(len(primary), dtype=int)
    pair_counts: dict[tuple[str, str], int] = {}
    anchors: list[tuple[int, int]] = []
    for _, i, j in candidates:
        pair = tuple(sorted((str(languages[i]), str(languages[j]))))
        if degrees[i] >= max_degree or degrees[j] >= max_degree:
            continue
        if pair_counts.get(pair, 0) >= pair_quota:
            continue
        anchors.append((i, j))
        degrees[i] += 1
        degrees[j] += 1
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    return anchors


def mine_consensus_repulsions(
    primary: np.ndarray,
    secondary: np.ndarray,
    languages: np.ndarray,
    r: int,
    max_degree: int,
    pair_quota: int,
) -> list[tuple[int, int]]:
    """Mine cross-language cannot-link candidates from agreed mutual far neighbors."""
    p_neighbors = bottom_cross_language_neighbors(primary, languages, r)
    s_neighbors = bottom_cross_language_neighbors(secondary, languages, r)
    p_sim = primary @ primary.T
    s_sim = secondary @ secondary.T
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(primary)):
        for j in p_neighbors[i].intersection(s_neighbors[i]):
            if j <= i or i not in p_neighbors[j] or i not in s_neighbors[j]:
                continue
            score = float(max(p_sim[i, j], s_sim[i, j]))
            candidates.append((score, i, j))
    candidates.sort()
    degrees = np.zeros(len(primary), dtype=int)
    pair_counts: dict[tuple[str, str], int] = {}
    repulsions: list[tuple[int, int]] = []
    for _, i, j in candidates:
        pair = tuple(sorted((str(languages[i]), str(languages[j]))))
        if degrees[i] >= max_degree or degrees[j] >= max_degree:
            continue
        if pair_counts.get(pair, 0) >= pair_quota:
            continue
        repulsions.append((i, j))
        degrees[i] += 1
        degrees[j] += 1
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    return repulsions


def safe_silhouette(x, labels: np.ndarray, sample_size: int = 300) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return -1.0
    if len(labels) <= sample_size:
        return float(silhouette_score(x, labels, metric="cosine"))
    rng = np.random.default_rng(0)
    mandatory = np.array([rng.choice(np.flatnonzero(labels == value)) for value in unique])
    remaining = np.setdiff1d(np.arange(len(labels)), mandatory, assume_unique=False)
    extra = rng.choice(remaining, size=sample_size - len(mandatory), replace=False)
    indices = np.concatenate([mandatory, extra])
    return float(silhouette_score(x[indices], labels[indices], metric="cosine"))


def cluster_metrics(
    labels: np.ndarray,
    truth: np.ndarray,
    languages: np.ndarray,
    true_k: int,
    stability: float | None = None,
) -> dict[str, float]:
    predicted_k = len(set(int(v) for v in labels if int(v) >= 0))
    if -1 in labels:
        predicted_k += 1
    fragmentation = np.mean(
        [len(np.unique(labels[truth == topic])) for topic in np.unique(truth)]
    )
    return {
        "v_measure": float(v_measure_score(truth, labels)),
        "ari": float(adjusted_rand_score(truth, labels)),
        "language_nmi": float(normalized_mutual_info_score(languages, labels)),
        "selected_k": int(predicted_k),
        "k_error": int(abs(predicted_k - true_k)),
        "fragmentation": float(fragmentation),
        "stability_ari": float(stability) if stability is not None else np.nan,
    }


def kmeans_silhouette(
    x, k_min: int, k_max: int, seed: int
) -> tuple[np.ndarray, float]:
    best_labels: np.ndarray | None = None
    best_score = -np.inf
    upper = min(k_max, x.shape[0] - 1)
    for k in range(k_min, upper + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300)
        labels = model.fit_predict(x)
        score = safe_silhouette(x, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    if best_labels is None:
        raise RuntimeError("No valid K-means solution")
    return best_labels, float(best_score)


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def anchor_component_kmeans(
    x: np.ndarray,
    anchors: list[tuple[int, int]],
    k_min: int,
    k_max: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    union = UnionFind(len(x))
    for i, j in anchors:
        union.union(i, j)
    roots = np.array([union.find(i) for i in range(len(x))])
    unique_roots, component_ids = np.unique(roots, return_inverse=True)
    component_x = np.vstack(
        [x[component_ids == idx].mean(axis=0) for idx in range(len(unique_roots))]
    )
    component_x = row_normalize(component_x)
    weights = np.bincount(component_ids).astype(float)
    best_labels: np.ndarray | None = None
    best_score = -np.inf
    for k in range(k_min, min(k_max, len(component_x) - 1) + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        model.fit(component_x, sample_weight=weights)
        labels = model.labels_[component_ids]
        score = safe_silhouette(x, labels)
        if score > best_score:
            best_score, best_labels = score, labels
    if best_labels is None:
        raise RuntimeError("Anchor components collapsed into fewer than two groups")
    return best_labels, float(best_score)


def signed_consensus_kmeans(
    x: np.ndarray,
    anchors: list[tuple[int, int]],
    repulsions: list[tuple[int, int]],
    k_min: int,
    k_max: int,
    seed: int,
    tolerance: float = 0.02,
    z_value: float = 1.645,
) -> tuple[np.ndarray, float, float]:
    """Select the smallest K on a one-standard-error signed-consensus plateau.

    ``tolerance`` (floor tau) and ``z_value`` default to the locked values; the
    post-lock sensitivity study (protocol b2-selection-rule-v1) varies them.
    """
    candidates: list[tuple[int, float, float, np.ndarray]] = []
    for k in range(k_min, min(k_max, len(x) - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
        positive = float(np.mean([labels[i] == labels[j] for i, j in anchors]))
        negative = float(np.mean([labels[i] != labels[j] for i, j in repulsions]))
        signed_score = 0.5 * (positive + negative)
        internal = safe_silhouette(x, labels)
        candidates.append((k, signed_score, internal, labels))
    if not candidates:
        raise RuntimeError("No signed-consensus solution")
    best = max(candidates, key=lambda candidate: (candidate[1], candidate[2]))
    eligible = [
        candidate
        for candidate in candidates
        if paired_signed_noninferior(
            candidate[3], best[3], anchors, repulsions, tolerance, z_value
        )
    ]
    selected = max(
        [candidate for candidate in eligible if candidate[0] == min(item[0] for item in eligible)],
        key=lambda candidate: candidate[2],
    )
    return selected[3], selected[2], selected[1]


def paired_signed_noninferior(
    candidate_labels: np.ndarray,
    best_labels: np.ndarray,
    anchors: list[tuple[int, int]],
    repulsions: list[tuple[int, int]],
    minimum_tolerance: float = 0.02,
    z_value: float = 1.645,
) -> bool:
    """One-sided paired noninferiority test over the exact signed-edge outcomes."""
    positive_delta = np.array(
        [
            float(best_labels[i] == best_labels[j])
            - float(candidate_labels[i] == candidate_labels[j])
            for i, j in anchors
        ]
    )
    negative_delta = np.array(
        [
            float(best_labels[i] != best_labels[j])
            - float(candidate_labels[i] != candidate_labels[j])
            for i, j in repulsions
        ]
    )
    active = [delta for delta in (positive_delta, negative_delta) if len(delta)]
    if not active:
        return True
    gap = float(np.mean([float(delta.mean()) for delta in active]))
    variances = [
        float(delta.var(ddof=1)) / len(delta) if len(delta) > 1 else 0.0
        for delta in active
    ]
    standard_error = float(np.sqrt(sum(variances)) / len(active))
    return gap <= max(minimum_tolerance, z_value * float(standard_error))


def dominates(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.all(left <= right) and np.any(left < right))


def crowding_distance(matrix: np.ndarray) -> np.ndarray:
    count, objectives = matrix.shape
    if count <= 2:
        return np.full(count, np.inf)
    distance = np.zeros(count, dtype=float)
    for column in range(objectives):
        order = np.argsort(matrix[:, column])
        distance[order[0]] = distance[order[-1]] = np.inf
        span = matrix[order[-1], column] - matrix[order[0], column]
        if span <= 1e-12:
            continue
        for position in range(1, count - 1):
            distance[order[position]] += (
                matrix[order[position + 1], column] - matrix[order[position - 1], column]
            ) / span
    return distance


@dataclass(frozen=True)
class Candidate:
    medoids: tuple[int, ...]
    objectives: tuple[float, float, float, float]
    labels: np.ndarray
    stability: float


class LBASBASearch:
    def __init__(
        self,
        x: np.ndarray,
        anchors: list[tuple[int, int]],
        repulsions: list[tuple[int, int]],
        k_min: int,
        k_max: int,
        seed: int,
        population: int,
        budget: int,
        perturbations: int,
    ):
        self.x = x
        self.anchors = anchors
        self.repulsions = repulsions
        self.k_min = k_min
        self.k_max = k_max
        self.rng = np.random.default_rng(seed)
        self.population = population
        self.budget = budget
        self.cache: dict[tuple[int, ...], Candidate] = {}
        self.archive: list[Candidate] = []
        self.views = [self._perturb() for _ in range(perturbations)]

    def _perturb(self) -> np.ndarray:
        mask = self.rng.binomial(1, 0.95, size=self.x.shape).astype(np.float32)
        return row_normalize(self.x * mask)

    def _assign(self, x: np.ndarray, medoids: tuple[int, ...]) -> np.ndarray:
        return np.argmax(x @ x[np.array(medoids)].T, axis=1).astype(int)

    def evaluate(self, medoids: Iterable[int]) -> Candidate:
        key = tuple(sorted(set(int(v) for v in medoids)))
        if key in self.cache:
            return self.cache[key]
        labels = self._assign(self.x, key)
        semantic = 1.0 - safe_silhouette(self.x, labels)
        perturbed_labels = [self._assign(view, key) for view in self.views]
        stability = float(
            np.mean([adjusted_rand_score(labels, other) for other in perturbed_labels])
        )
        positive_agreement = (
            float(np.mean([labels[i] == labels[j] for i, j in self.anchors]))
            if self.anchors
            else 1.0
        )
        negative_agreement = (
            float(np.mean([labels[i] != labels[j] for i, j in self.repulsions]))
            if self.repulsions
            else 1.0
        )
        signed_agreement = 0.5 * (positive_agreement + negative_agreement)
        candidate = Candidate(
            key,
            (semantic, 1.0 - stability, 1.0 - signed_agreement, len(key) / self.k_max),
            labels,
            stability,
        )
        self.cache[key] = candidate
        return candidate

    def _random_medoids(self) -> tuple[int, ...]:
        k = int(self.rng.integers(self.k_min, self.k_max + 1))
        first = int(self.rng.integers(len(self.x)))
        medoids = [first]
        while len(medoids) < k:
            similarity = np.max(self.x @ self.x[np.array(medoids)].T, axis=1)
            distance = np.maximum(1.0 - similarity, 1e-8)
            distance[np.array(medoids)] = 0.0
            probabilities = distance / distance.sum()
            medoids.append(int(self.rng.choice(len(self.x), p=probabilities)))
        return tuple(sorted(set(medoids)))

    def _kmeans_medoids(self, k: int) -> tuple[int, ...]:
        model = KMeans(
            n_clusters=k,
            n_init=3,
            random_state=int(self.rng.integers(0, 2**31 - 1)),
            max_iter=200,
        ).fit(self.x)
        medoids: list[int] = []
        for cluster in range(k):
            members = np.flatnonzero(model.labels_ == cluster)
            similarities = self.x[members] @ row_normalize(model.cluster_centers_[[cluster]]).T
            medoids.append(int(members[np.argmax(similarities[:, 0])]))
        return tuple(sorted(set(medoids)))

    def _mutate(self, parent: Candidate) -> tuple[int, ...]:
        medoids = list(parent.medoids)
        labels = parent.labels
        operation = self.rng.choice(["swap", "relocate", "split", "merge"])
        if operation == "split" and len(medoids) < self.k_max:
            view_labels = [self._assign(view, parent.medoids) for view in self.views]
            disagreement = np.mean(
                np.vstack([other != labels for other in view_labels]), axis=0
            )
            violation = np.zeros(len(self.x), dtype=float)
            for i, j in self.repulsions:
                if labels[i] == labels[j]:
                    violation[i] += 1
                    violation[j] += 1
            cluster_scores = [
                (violation[labels == cluster].mean() + disagreement[labels == cluster].mean())
                if np.any(labels == cluster)
                else -1
                for cluster in range(len(medoids))
            ]
            cluster = int(np.argmax(cluster_scores))
            members = np.flatnonzero(labels == cluster)
            new_medoid = int(members[np.argmax(violation[members] + disagreement[members])])
            medoids.append(new_medoid)
        elif operation == "merge" and len(medoids) > self.k_min:
            counts: dict[tuple[int, int], int] = {}
            for i, j in self.anchors:
                a, b = sorted((int(labels[i]), int(labels[j])))
                if a != b:
                    counts[(a, b)] = counts.get((a, b), 0) + 1
            if counts:
                a, b = max(counts, key=counts.get)
            else:
                medoid_sim = self.x[np.array(medoids)] @ self.x[np.array(medoids)].T
                np.fill_diagonal(medoid_sim, -np.inf)
                a, b = np.unravel_index(np.argmax(medoid_sim), medoid_sim.shape)
            sizes = np.bincount(labels, minlength=len(medoids))
            remove = b if sizes[a] >= sizes[b] else a
            medoids.pop(int(remove))
        elif operation == "relocate":
            cluster = int(self.rng.integers(len(medoids)))
            members = np.flatnonzero(labels == cluster)
            if len(members):
                local_sim = self.x[members] @ self.x[members].T
                medoids[cluster] = int(members[np.argmax(local_sim.mean(axis=1))])
        else:
            similarity = self.x @ self.x[np.array(medoids)].T
            ordered = np.sort(similarity, axis=1)
            margins = ordered[:, -1] - ordered[:, -2]
            available = np.array([i for i in range(len(self.x)) if i not in medoids])
            pool = available[np.argsort(margins[available])[: min(30, len(available))]]
            medoids[int(self.rng.integers(len(medoids)))] = int(self.rng.choice(pool))
        return tuple(sorted(set(medoids)))

    def _update_archive(self, candidates: Iterable[Candidate]) -> None:
        combined = {candidate.medoids: candidate for candidate in [*self.archive, *candidates]}
        values = list(combined.values())
        front = [
            candidate
            for candidate in values
            if not any(
                dominates(np.array(other.objectives), np.array(candidate.objectives))
                for other in values
                if other.medoids != candidate.medoids
            )
        ]
        if len(front) > 100:
            matrix = np.array([candidate.objectives for candidate in front])
            keep = np.argsort(-crowding_distance(matrix))[:100]
            front = [front[int(i)] for i in keep]
        self.archive = front

    def run(self) -> Candidate:
        seeded = [
            self.evaluate(self._kmeans_medoids(k))
            for k in range(self.k_min, self.k_max + 1)
            if len(self.cache) < self.budget
        ]
        generation = seeded + [
            self.evaluate(self._random_medoids())
            for _ in range(max(0, self.population - len(seeded)))
            if len(self.cache) < self.budget
        ]
        self._update_archive(generation)
        while len(self.cache) < self.budget:
            matrix = np.array([candidate.objectives for candidate in self.archive])
            parent_order = np.argsort(-crowding_distance(matrix))
            parents = [self.archive[int(i)] for i in parent_order[: min(6, len(parent_order))]]
            children: list[Candidate] = []
            for parent in parents:
                for _ in range(4):
                    if len(self.cache) >= self.budget:
                        break
                    children.append(self.evaluate(self._mutate(parent)))
            while len(children) < self.population and len(self.cache) < self.budget:
                children.append(self.evaluate(self._random_medoids()))
            if not children:
                break
            self._update_archive(children)
        matrix = np.array([candidate.objectives for candidate in self.archive])
        scaled = (matrix - matrix.min(axis=0)) / np.maximum(
            matrix.max(axis=0) - matrix.min(axis=0), 1e-12
        )
        return self.archive[int(np.argmin(np.linalg.norm(scaled, axis=1)))]


@dataclass
class PrototypeCandidate:
    centers: np.ndarray
    objectives: tuple[float, float, float, float]
    labels: np.ndarray
    stability: float


class PrototypeSearchBase:
    """Shared signed-consensus centroid search used by BA and evolutionary control."""

    def __init__(
        self,
        x: np.ndarray,
        anchors: list[tuple[int, int]],
        repulsions: list[tuple[int, int]],
        k_min: int,
        k_max: int,
        seed: int,
        population: int,
        budget: int,
        perturbations: int,
        selection_tolerance: float = 0.02,
        selection_z: float = 1.645,
        use_stability: bool = True,
        use_positive: bool = True,
        use_negative: bool = True,
        allow_k_moves: bool = True,
        recruitment: str = "ranked",
    ):
        self.x = x
        self.anchors = anchors
        self.repulsions = repulsions
        self.k_min = k_min
        self.k_max = k_max
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.population_size = population
        self.budget = budget
        self.selection_tolerance = selection_tolerance
        self.selection_z = selection_z
        self.use_stability = use_stability
        self.use_positive = use_positive
        self.use_negative = use_negative
        self.allow_k_moves = allow_k_moves
        if recruitment not in {"ranked", "uniform"}:
            raise ValueError("recruitment must be 'ranked' or 'uniform'")
        self.recruitment = recruitment
        self.evaluations = 0
        self.archive: list[PrototypeCandidate] = []
        self.masks = [
            self.rng.binomial(1, 0.95, size=x.shape[1]).astype(np.float32)
            for _ in range(perturbations)
        ]

    def assign(self, x: np.ndarray, centers: np.ndarray) -> np.ndarray:
        return np.argmax(x @ row_normalize(centers).T, axis=1).astype(int)

    def lloyd(self, centers: np.ndarray, iterations: int = 4) -> np.ndarray:
        centers = row_normalize(centers.copy())
        for _ in range(iterations):
            labels = self.assign(self.x, centers)
            revised = []
            for cluster in range(len(centers)):
                members = self.x[labels == cluster]
                revised.append(members.mean(axis=0) if len(members) else centers[cluster])
            centers = row_normalize(np.vstack(revised))
        return centers

    def kmeans_centers(self, k: int, salt: int = 0) -> np.ndarray:
        random_state = (self.seed * 1009 + k * 9176 + salt * 37) % (2**31 - 1)
        model = KMeans(n_clusters=k, n_init=5, random_state=random_state, max_iter=200)
        model.fit(self.x)
        return row_normalize(model.cluster_centers_).astype(np.float32)

    def evaluate(self, centers: np.ndarray) -> PrototypeCandidate:
        centers = self.lloyd(centers)
        labels = self.assign(self.x, centers)
        semantic = 1.0 - safe_silhouette(self.x, labels)
        perturbed_partitions = []
        for mask in self.masks:
            view = row_normalize(self.x * mask)
            view_centers = np.vstack(
                [
                    view[labels == cluster].mean(axis=0)
                    if np.any(labels == cluster)
                    else centers[cluster] * mask
                    for cluster in range(len(centers))
                ]
            )
            perturbed_partitions.append(self.assign(view, row_normalize(view_centers)))
        stability = float(
            np.mean([adjusted_rand_score(labels, other) for other in perturbed_partitions])
        )
        signed_parts = []
        if self.use_positive and self.anchors:
            signed_parts.append(float(np.mean([labels[i] == labels[j] for i, j in self.anchors])))
        if self.use_negative and self.repulsions:
            signed_parts.append(float(np.mean([labels[i] != labels[j] for i, j in self.repulsions])))
        signed = float(np.mean(signed_parts)) if signed_parts else 0.0
        self.evaluations += 1
        return PrototypeCandidate(
            centers,
            (
                semantic,
                1.0 - stability if self.use_stability else 0.0,
                1.0 - signed,
                len(centers) / self.k_max,
            ),
            labels,
            stability,
        )

    def initialize(self) -> list[PrototypeCandidate]:
        candidates = []
        for k in range(self.k_min, self.k_max + 1):
            if self.evaluations >= self.budget:
                break
            candidates.append(self.evaluate(self.kmeans_centers(k)))
        salt = 1
        while len(candidates) < self.population_size and self.evaluations < self.budget:
            k = int(self.rng.integers(self.k_min, self.k_max + 1))
            candidates.append(self.evaluate(self.kmeans_centers(k, salt)))
            salt += 1
        return candidates

    def mutate(self, parent: PrototypeCandidate) -> np.ndarray:
        centers = parent.centers.copy()
        labels = parent.labels
        operations = ["swap", "relocate"]
        if self.allow_k_moves:
            operations.extend(["split", "merge"])
        operation = self.rng.choice(operations)
        if operation == "split" and len(centers) < self.k_max:
            violation = np.zeros(len(self.x), dtype=float)
            for i, j in self.repulsions:
                if labels[i] == labels[j]:
                    violation[i] += 1
                    violation[j] += 1
            distance = 1.0 - np.max(self.x @ centers.T, axis=1)
            score = violation + distance / max(float(distance.std()), 1e-6)
            centers = np.vstack([centers, self.x[int(np.argmax(score))]])
        elif operation == "merge" and len(centers) > self.k_min:
            counts: dict[tuple[int, int], int] = {}
            for i, j in self.anchors:
                a, b = sorted((int(labels[i]), int(labels[j])))
                if a != b:
                    counts[(a, b)] = counts.get((a, b), 0) + 1
            if counts:
                left, right = max(counts, key=counts.get)
            else:
                similarities = centers @ centers.T
                np.fill_diagonal(similarities, -np.inf)
                left, right = np.unravel_index(np.argmax(similarities), similarities.shape)
            sizes = np.bincount(labels, minlength=len(centers)).astype(float)
            merged = (sizes[left] * centers[left] + sizes[right] * centers[right]) / max(
                sizes[left] + sizes[right], 1.0
            )
            keep = [index for index in range(len(centers)) if index not in (left, right)]
            centers = np.vstack([centers[keep], merged])
        elif operation == "relocate":
            cluster = int(self.rng.integers(len(centers)))
            members = np.flatnonzero(labels == cluster)
            if len(members):
                sample_size = max(1, int(0.8 * len(members)))
                sample = self.rng.choice(members, size=sample_size, replace=False)
                centers[cluster] = self.x[sample].mean(axis=0)
        else:
            similarity = self.x @ centers.T
            ordered = np.sort(similarity, axis=1)
            margins = ordered[:, -1] - ordered[:, -2]
            uncertain = np.argsort(margins)[: min(30, len(margins))]
            cluster = int(self.rng.integers(len(centers)))
            centers[cluster] = self.x[int(self.rng.choice(uncertain))]
        return self.lloyd(centers)

    def update_archive(self, candidates: Iterable[PrototypeCandidate]) -> None:
        values = [*self.archive, *candidates]
        front = [
            candidate
            for index, candidate in enumerate(values)
            if not any(
                dominates(np.array(other.objectives), np.array(candidate.objectives))
                for other_index, other in enumerate(values)
                if other_index != index
            )
        ]
        if len(front) > 100:
            matrix = np.array([candidate.objectives for candidate in front])
            keep = np.argsort(-crowding_distance(matrix))[:100]
            front = [front[int(index)] for index in keep]
        self.archive = front

    def select_final(self) -> PrototypeCandidate:
        best = max(
            self.archive,
            key=lambda candidate: (
                1.0 - candidate.objectives[2],
                1.0 - candidate.objectives[0],
            ),
        )
        eligible = [
            candidate
            for candidate in self.archive
            if paired_signed_noninferior(
                candidate.labels,
                best.labels,
                self.anchors,
                self.repulsions,
                self.selection_tolerance,
                self.selection_z,
            )
        ]
        minimum_k = min(len(candidate.centers) for candidate in eligible)
        eligible = [candidate for candidate in eligible if len(candidate.centers) == minimum_k]
        return min(eligible, key=lambda c: (c.objectives[0], c.objectives[1]))


class LBAPrototypeBees(PrototypeSearchBase):
    def run(self) -> PrototypeCandidate:
        generation = self.initialize()
        self.update_archive(generation)
        while self.evaluations < self.budget:
            matrix = np.array([candidate.objectives for candidate in self.archive])
            selected = []
            if self.recruitment == "uniform":
                selected = list(
                    map(
                        int,
                        self.rng.choice(
                            len(self.archive),
                            size=min(6, len(self.archive)),
                            replace=False,
                        ),
                    )
                )
            else:
                spans = np.maximum(matrix.max(axis=0) - matrix.min(axis=0), 1e-12)
                scaled = (matrix - matrix.min(axis=0)) / spans
                exploitation = np.argsort(
                    scaled[:, 2]
                    + 0.25 * scaled[:, 0]
                    + 0.10 * scaled[:, 1]
                    + 0.05 * scaled[:, 3]
                )
                exploration = np.argsort(-crowding_distance(matrix))
                for index in [*exploitation[:3], *exploration]:
                    if int(index) not in selected:
                        selected.append(int(index))
                    if len(selected) == min(6, len(self.archive)):
                        break
            parents = [self.archive[index] for index in selected]
            children = []
            for rank, parent in enumerate(parents):
                recruits = 5 if rank < 2 else 3
                for _ in range(recruits):
                    if self.evaluations >= self.budget:
                        break
                    children.append(self.evaluate(self.mutate(parent)))
            while len(children) < self.population_size and self.evaluations < self.budget:
                k = int(self.rng.integers(self.k_min, self.k_max + 1))
                children.append(self.evaluate(self.kmeans_centers(k, self.evaluations)))
            self.update_archive(children)
        return self.select_final()


class MatchedEvolutionarySearch(PrototypeSearchBase):
    """Nondominated sorting and crowding control with the same mutation operators."""

    def nondominated_rank(self, population: list[PrototypeCandidate]) -> np.ndarray:
        remaining = list(range(len(population)))
        ranks = np.full(len(population), np.inf)
        rank = 0
        while remaining:
            front = [
                i
                for i in remaining
                if not any(
                    dominates(
                        np.array(population[j].objectives), np.array(population[i].objectives)
                    )
                    for j in remaining
                    if j != i
                )
            ]
            for i in front:
                ranks[i] = rank
            remaining = [i for i in remaining if i not in front]
            rank += 1
        return ranks

    def environmental_select(
        self, population: list[PrototypeCandidate]
    ) -> list[PrototypeCandidate]:
        ranks = self.nondominated_rank(population)
        selected: list[PrototypeCandidate] = []
        for rank in sorted(np.unique(ranks)):
            front_indices = np.flatnonzero(ranks == rank)
            front = [population[int(i)] for i in front_indices]
            if len(selected) + len(front) <= self.population_size:
                selected.extend(front)
            else:
                matrix = np.array([candidate.objectives for candidate in front])
                order = np.argsort(-crowding_distance(matrix))
                needed = self.population_size - len(selected)
                selected.extend(front[int(i)] for i in order[:needed])
                break
        return selected

    def run(self) -> PrototypeCandidate:
        population = self.environmental_select(self.initialize())
        self.update_archive(population)
        while self.evaluations < self.budget:
            ranks = self.nondominated_rank(population)
            matrix = np.array([candidate.objectives for candidate in population])
            crowding = crowding_distance(matrix)
            children: list[PrototypeCandidate] = []
            while len(children) < self.population_size and self.evaluations < self.budget:
                a, b = self.rng.integers(0, len(population), size=2)
                winner = a if (ranks[a], -crowding[a]) < (ranks[b], -crowding[b]) else b
                children.append(self.evaluate(self.mutate(population[int(winner)])))
            population = self.environmental_select([*population, *children])
            self.update_archive(population)
        return self.select_final()


def anchor_audit(
    anchors: list[tuple[int, int]], repulsions: list[tuple[int, int]], truth: np.ndarray
) -> dict[str, float]:
    positive_vertices = {value for pair in anchors for value in pair}
    negative_vertices = {value for pair in repulsions for value in pair}
    vertices = positive_vertices.union(negative_vertices)
    minimum_edges = max(10, int(np.ceil(0.05 * len(truth))))
    graph_sufficient = (
        len(anchors) >= minimum_edges
        and len(positive_vertices) / len(truth) >= 0.10
        and len(repulsions) >= minimum_edges
        and len(negative_vertices) / len(truth) >= 0.10
    )
    return {
        "anchor_count": len(anchors),
        "anchor_precision": (
            float(np.mean([truth[i] == truth[j] for i, j in anchors])) if anchors else np.nan
        ),
        "attraction_coverage": len(positive_vertices) / len(truth),
        "repulsion_count": len(repulsions),
        "repulsion_precision": (
            float(np.mean([truth[i] != truth[j] for i, j in repulsions]))
            if repulsions
            else np.nan
        ),
        "repulsion_coverage": len(negative_vertices) / len(truth),
        "anchor_coverage": len(vertices) / len(truth),
        "minimum_edge_count": minimum_edges,
        "graph_sufficient": graph_sufficient,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible SIB-200 LBA-SBA pilot")
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    parser.add_argument("--topics", nargs="+", type=int, default=list(range(len(TOPIC_NAMES))))
    parser.add_argument("--per-topic-language", type=int, default=12)
    parser.add_argument(
        "--language-counts",
        nargs="+",
        type=int,
        help="Optional per-topic counts in the same order as --languages.",
    )
    parser.add_argument("--data-seed", type=int, default=2027)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=28)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--budget", type=int, default=240)
    parser.add_argument("--perturbations", type=int, default=3)
    parser.add_argument("--anchor-r", type=int, default=5)
    parser.add_argument("--anchor-threshold", type=float, default=0.25)
    parser.add_argument("--anchor-max-degree", type=int, default=10)
    parser.add_argument("--anchor-pair-quota", type=int, default=60)
    parser.add_argument("--repulsion-r", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--selection-tolerance",
        type=float,
        default=0.02,
        help="Plateau floor tau of the signed noninferiority rule (locked value 0.02).",
    )
    parser.add_argument(
        "--selection-z",
        type=float,
        default=1.645,
        help="One-sided z of the signed noninferiority rule (locked value 1.645).",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Write config, manifest, dataset hash, embedding cache and signed graph, "
            "then stop. Used by post-lock replays that run their own method sets."
        ),
    )
    parser.add_argument(
        "--skip-retired-medoid",
        action="store_true",
        help=(
            "Skip the development-only medoid search that was retired after the "
            "prototype diagnostic. Its archived negative result remains reported."
        ),
    )
    parser.add_argument("--primary-model", default="intfloat/multilingual-e5-small")
    parser.add_argument(
        "--secondary-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    parser.add_argument("--output", default=str(EXP_ROOT / "results" / "pilot"))
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output.resolve())
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Loading SIB-200 and constructing disjoint-source mixture...", flush=True)
    data = load_balanced_unaligned_sib200(
        args.languages,
        args.per_topic_language,
        args.data_seed,
        args.topics,
        args.language_counts,
    )
    manifest = data[["index_id", "label", "language"]].copy()
    manifest["topic_name"] = manifest.label.map(dict(enumerate(TOPIC_NAMES)))
    manifest.to_csv(output / "manifest.csv", index=False)
    text_hash = hashlib.sha256("\n".join(data.text).encode("utf-8")).hexdigest()
    dataset_meta = {
        "rows": len(data),
        "languages": args.languages,
        "language_counts": args.language_counts or [args.per_topic_language] * len(args.languages),
        "topic_ids": args.topics,
        "topics": int(data.label.nunique()),
        "disjoint_source_ids": bool(not data.index_id.duplicated().any()),
        "text_sha256": text_hash,
    }
    (output / "dataset.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    texts = data.text.astype(str).tolist()
    cache_payload = {
        "dataset": text_hash,
        "primary": args.primary_model,
        "secondary": args.secondary_model,
    }
    key = stable_key(cache_payload)
    print("Encoding primary view...", flush=True)
    primary = encode_texts(
        texts, args.primary_model, "query: ", f"{key}-primary", args.batch_size
    )
    print("Encoding secondary view...", flush=True)
    secondary = encode_texts(
        texts, args.secondary_model, "", f"{key}-secondary", args.batch_size
    )
    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    anchors = mine_consensus_anchors(
        primary,
        secondary,
        languages,
        args.anchor_r,
        args.anchor_threshold,
        args.anchor_max_degree,
        args.anchor_pair_quota,
    )
    repulsions = mine_consensus_repulsions(
        primary,
        secondary,
        languages,
        args.repulsion_r,
        args.anchor_max_degree,
        args.anchor_pair_quota,
    )
    audit = anchor_audit(anchors, repulsions, truth)
    (output / "anchors.json").write_text(
        json.dumps({"positive_edges": anchors, "negative_edges": repulsions, **audit}, indent=2),
        encoding="utf-8",
    )
    print(f"Anchors: {audit}", flush=True)
    if not audit["graph_sufficient"]:
        (output / "abstention.json").write_text(
            json.dumps(
                {
                    "reason": "insufficient_signed_graph",
                    "rule": "both signs require max(10, ceil(0.05*N)) edges and 10% vertex coverage",
                    **audit,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Abstaining: signed graph does not satisfy the locked support rule.", flush=True)
        return
    if args.prepare_only:
        (output / "prepared.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("Prepared task inputs; --prepare-only set, no methods run.", flush=True)
        return

    tfidf = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True
    ).fit_transform(texts)
    tfidf = normalize(tfidf)
    centered_primary = residualize_language_centroids(primary, languages)
    records: list[dict] = []
    for seed in args.seeds:
        seed_everything(seed)
        methods: list[tuple[str, np.ndarray, float, float | None]] = []

        start = time.perf_counter()
        labels, internal = kmeans_silhouette(tfidf, args.k_min, args.k_max, seed)
        methods.append(("tfidf_kmeans_silhouette", labels, internal, None))
        tfidf_time = time.perf_counter() - start

        start = time.perf_counter()
        labels, internal = kmeans_silhouette(primary, args.k_min, args.k_max, seed)
        methods.append(("embedding_kmeans_silhouette", labels, internal, None))
        embedding_time = time.perf_counter() - start

        start = time.perf_counter()
        labels, internal = kmeans_silhouette(centered_primary, args.k_min, args.k_max, seed)
        methods.append(("centered_embedding_kmeans_silhouette", labels, internal, None))
        centered_time = time.perf_counter() - start

        start = time.perf_counter()
        oracle = KMeans(n_clusters=int(data.label.nunique()), n_init=30, random_state=seed)
        labels = oracle.fit_predict(centered_primary)
        internal = safe_silhouette(centered_primary, labels)
        methods.append(("centered_embedding_oracle_k", labels, internal, None))
        oracle_time = time.perf_counter() - start

        start = time.perf_counter()
        labels, internal = anchor_component_kmeans(
            centered_primary, anchors, args.k_min, args.k_max, seed
        )
        methods.append(("same_anchor_component_kmeans", labels, internal, None))
        anchor_time = time.perf_counter() - start

        start = time.perf_counter()
        labels, internal, signed_score = signed_consensus_kmeans(
            centered_primary,
            anchors,
            repulsions,
            args.k_min,
            args.k_max,
            seed,
            tolerance=args.selection_tolerance,
            z_value=args.selection_z,
        )
        methods.append(("signed_consensus_kmeans", labels, internal, None))
        signed_time = time.perf_counter() - start

        medoid_search = None
        medoid_time = np.nan
        if not args.skip_retired_medoid:
            start = time.perf_counter()
            medoid_search = LBASBASearch(
                centered_primary,
                anchors,
                repulsions,
                args.k_min,
                args.k_max,
                seed,
                args.population,
                args.budget,
                args.perturbations,
            )
            medoid_winner = medoid_search.run()
            pd.DataFrame(
                [
                    {
                        "k": len(candidate.medoids),
                        "semantic_loss": candidate.objectives[0],
                        "stability_loss": candidate.objectives[1],
                        "signed_constraint_loss": candidate.objectives[2],
                        "complexity": candidate.objectives[3],
                    }
                    for candidate in medoid_search.archive
                ]
            ).to_csv(output / f"pareto-archive-medoid-seed{seed}.csv", index=False)
            methods.append(
                (
                    "lba_sba_medoid",
                    medoid_winner.labels,
                    1.0 - medoid_winner.objectives[0],
                    medoid_winner.stability,
                )
            )
            medoid_time = time.perf_counter() - start

        start = time.perf_counter()
        bees_search = LBAPrototypeBees(
            centered_primary,
            anchors,
            repulsions,
            args.k_min,
            args.k_max,
            seed,
            args.population,
            args.budget,
            args.perturbations,
            selection_tolerance=args.selection_tolerance,
            selection_z=args.selection_z,
        )
        bees_winner = bees_search.run()
        pd.DataFrame(
            [
                {
                    "k": len(candidate.centers),
                    "semantic_loss": candidate.objectives[0],
                    "stability_loss": candidate.objectives[1],
                    "signed_constraint_loss": candidate.objectives[2],
                    "complexity": candidate.objectives[3],
                }
                for candidate in bees_search.archive
            ]
        ).to_csv(output / f"pareto-archive-bees-seed{seed}.csv", index=False)
        methods.append(
            (
                "lba_sba_prototype_bees",
                bees_winner.labels,
                1.0 - bees_winner.objectives[0],
                bees_winner.stability,
            )
        )
        bees_time = time.perf_counter() - start

        start = time.perf_counter()
        evolutionary_search = MatchedEvolutionarySearch(
            centered_primary,
            anchors,
            repulsions,
            args.k_min,
            args.k_max,
            seed,
            args.population,
            args.budget,
            args.perturbations,
            selection_tolerance=args.selection_tolerance,
            selection_z=args.selection_z,
        )
        evolutionary_winner = evolutionary_search.run()
        pd.DataFrame(
            [
                {
                    "k": len(candidate.centers),
                    "semantic_loss": candidate.objectives[0],
                    "stability_loss": candidate.objectives[1],
                    "signed_constraint_loss": candidate.objectives[2],
                    "complexity": candidate.objectives[3],
                }
                for candidate in evolutionary_search.archive
            ]
        ).to_csv(output / f"pareto-archive-evolutionary-seed{seed}.csv", index=False)
        methods.append(
            (
                "matched_evolutionary",
                evolutionary_winner.labels,
                1.0 - evolutionary_winner.objectives[0],
                evolutionary_winner.stability,
            )
        )
        evolutionary_time = time.perf_counter() - start

        runtimes = {
            "tfidf_kmeans_silhouette": tfidf_time,
            "embedding_kmeans_silhouette": embedding_time,
            "centered_embedding_kmeans_silhouette": centered_time,
            "centered_embedding_oracle_k": oracle_time,
            "same_anchor_component_kmeans": anchor_time,
            "signed_consensus_kmeans": signed_time,
            "lba_sba_medoid": medoid_time,
            "lba_sba_prototype_bees": bees_time,
            "matched_evolutionary": evolutionary_time,
        }
        evaluations = {
            "lba_sba_prototype_bees": bees_search.evaluations,
            "matched_evolutionary": evolutionary_search.evaluations,
        }
        if medoid_search is not None:
            evaluations["lba_sba_medoid"] = len(medoid_search.cache)
        for method, labels, internal, stability in methods:
            metric = cluster_metrics(labels, truth, languages, int(data.label.nunique()), stability)
            records.append(
                {
                    "seed": seed,
                    "method": method,
                    "silhouette": internal,
                    "runtime_seconds": runtimes[method],
                    "objective_evaluations": evaluations.get(method, np.nan),
                    **metric,
                    **audit,
                }
            )
            pd.DataFrame(
                {
                    "index_id": data.index_id,
                    "language": languages,
                    "gold_topic": truth,
                    "predicted_cluster": labels,
                }
            ).to_csv(output / f"assignments-{method}-seed{seed}.csv", index=False)
        pd.DataFrame(records).to_csv(output / "runs.checkpoint.csv", index=False)
        print(f"Finished seed {seed}", flush=True)

    runs = pd.DataFrame(records)
    runs.to_csv(output / "runs.csv", index=False)
    summary = (
        runs.groupby("method")
        .agg(
            v_measure_mean=("v_measure", "mean"),
            v_measure_sd=("v_measure", "std"),
            ari_mean=("ari", "mean"),
            language_nmi_mean=("language_nmi", "mean"),
            selected_k_median=("selected_k", "median"),
            k_error_mean=("k_error", "mean"),
            fragmentation_mean=("fragmentation", "mean"),
            stability_mean=("stability_ari", "mean"),
            runtime_mean_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output / "summary.csv", index=False)
    (output / "summary.tex").write_text(
        summary.to_latex(index=False, float_format=lambda value: f"{value:.3f}"),
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

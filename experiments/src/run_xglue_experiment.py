from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from run_experiment import (
    EXP_ROOT,
    LBAPrototypeBees,
    MatchedEvolutionarySearch,
    anchor_audit,
    cluster_metrics,
    encode_texts,
    kmeans_silhouette,
    mine_consensus_anchors,
    mine_consensus_repulsions,
    residualize_language_centroids,
    safe_silhouette,
    seed_everything,
    signed_consensus_kmeans,
    stable_key,
)


CATEGORY_NAMES = [
    "foodanddrink",
    "sports",
    "travel",
    "finance",
    "lifestyle",
    "news",
    "entertainment",
    "health",
    "video",
    "autos",
]


def load_xglue_nc(
    languages: list[str], counts: list[int], seed: int
) -> tuple[pd.DataFrame, list[str]]:
    if len(languages) != len(counts):
        raise ValueError("--languages and --language-counts must have equal length")
    if any(count <= 0 for count in counts):
        raise ValueError("All language counts must be positive")
    mirror_language_order = ["de", "en", "es", "fr", "ru"]
    dataset = load_dataset(
        "SetFit/xglue_nc",
        split="validation",
        cache_dir=str(EXP_ROOT / "cache" / "datasets"),
    )
    if len(dataset) != 50_000:
        raise ValueError(f"Expected 50,000 XGLUE validation rows, found {len(dataset)}")
    frames: dict[str, pd.DataFrame] = {}
    for language in languages:
        language_position = mirror_language_order.index(language)
        start = 10_000 * language_position
        frame = dataset.select(range(start, start + 10_000)).to_pandas().copy()
        required = {"text", "label", "label_text", "id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Unexpected XGLUE NC columns: {sorted(frame.columns)}")
        frame = frame.dropna(subset=list(required))
        if sorted(frame.id.astype(int).unique()) != list(range(10_000)):
            raise ValueError(f"Unexpected row identifiers in XGLUE validation.{language}")
        frame["document"] = frame.text.astype(str).str.strip()
        frame = frame[frame.document.str.len() > 2].copy()
        frame["source_id"] = [
            hashlib.sha256(text.encode("utf-8")).hexdigest() for text in frame.document
        ]
        frame = frame.drop_duplicates("source_id")
        frame["language"] = language
        frame["label"] = frame.label.astype(int)
        observed_names = dict(frame[["label", "label_text"]].drop_duplicates().values)
        if observed_names != dict(enumerate(CATEGORY_NAMES)):
            raise ValueError(f"Unexpected XGLUE label mapping: {observed_names}")
        frames[language] = frame

    rng = np.random.default_rng(seed)
    selected: list[pd.DataFrame] = []
    used_sources: set[str] = set()
    for label in range(len(CATEGORY_NAMES)):
        for language, count in zip(languages, counts):
            candidates = frames[language].loc[frames[language].label == label].sample(
                frac=1.0, random_state=int(rng.integers(2**31 - 1))
            )
            keep: list[int] = []
            for index, row in candidates.iterrows():
                source_id = str(row.source_id)
                if source_id in used_sources:
                    continue
                used_sources.add(source_id)
                keep.append(index)
                if len(keep) == count:
                    break
            if len(keep) != count:
                raise ValueError(
                    f"Insufficient unique rows for label={label}, language={language}, "
                    f"requested={count}, available={len(keep)}"
                )
            selected.append(candidates.loc[keep])
    result = pd.concat(selected, ignore_index=True)
    result["category"] = result.label.map(dict(enumerate(CATEGORY_NAMES)))
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if result.source_id.duplicated().any():
        raise AssertionError("Prospective task contains duplicate content hashes")
    return result, CATEGORY_NAMES


def within_topic_language_nmi(
    labels: np.ndarray, truth: np.ndarray, languages: np.ndarray
) -> float:
    total = len(labels)
    weighted = 0.0
    for topic in np.unique(truth):
        mask = truth == topic
        weighted += (int(mask.sum()) / total) * normalized_mutual_info_score(
            languages[mask], labels[mask], average_method="arithmetic"
        )
    return float(weighted)


def save_archive(path: Path, archive) -> None:
    pd.DataFrame(
        [
            {
                "k": len(candidate.centers),
                "semantic_loss": candidate.objectives[0],
                "stability_loss": candidate.objectives[1],
                "signed_constraint_loss": candidate.objectives[2],
                "complexity": candidate.objectives[3],
            }
            for candidate in archive
        ]
    ).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prospectively locked XGLUE NC experiment")
    parser.add_argument("--languages", nargs="+", required=True)
    parser.add_argument("--language-counts", nargs="+", type=int, required=True)
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=28)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--perturbations", type=int, default=3)
    parser.add_argument("--anchor-r", type=int, default=5)
    parser.add_argument("--anchor-threshold", type=float, default=0.25)
    parser.add_argument("--anchor-max-degree", type=int, default=10)
    parser.add_argument("--anchor-pair-quota", type=int, default=60)
    parser.add_argument("--repulsion-r", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--primary-model", default="intfloat/multilingual-e5-small")
    parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        default="xglue-prospective-v1.json",
        help="Protocol file under experiments/protocols recorded in config.json.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write inputs, embedding cache and signed graph, then stop (post-lock replays).",
    )
    args = parser.parse_args()

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output.resolve())
    config["protocol"] = str(
        (EXP_ROOT / "protocols" / args.protocol).resolve()
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    task_started = time.perf_counter()
    stage_times: dict[str, float] = {}
    started = time.perf_counter()
    data, topic_names = load_xglue_nc(
        args.languages, args.language_counts, args.data_seed
    )
    stage_times["dataset_load_and_sampling_seconds"] = time.perf_counter() - started
    data[["source_id", "language", "category", "label"]].to_csv(
        output / "manifest.csv", index=False
    )
    texts = data.document.astype(str).tolist()
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    (output / "dataset.json").write_text(
        json.dumps(
            {
                "source": "microsoft/xglue",
                "transport_mirror": "SetFit/xglue_nc",
                "configuration": "nc",
                "split": "validation.<language>",
                "rows": len(data),
                "languages": args.languages,
                "language_counts_per_topic": args.language_counts,
                "topics": topic_names,
                "exact_content_disjoint": True,
                "text_sha256": text_hash,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    key = stable_key(
        {"dataset": text_hash, "primary": args.primary_model, "secondary": args.secondary_model}
    )
    started = time.perf_counter()
    primary = encode_texts(
        texts, args.primary_model, "query: ", f"{key}-primary", args.batch_size
    )
    stage_times["primary_embedding_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    secondary = encode_texts(
        texts, args.secondary_model, "", f"{key}-secondary", args.batch_size
    )
    stage_times["secondary_embedding_seconds"] = time.perf_counter() - started

    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    true_k = len(topic_names)
    started = time.perf_counter()
    centered = residualize_language_centroids(primary, languages)
    stage_times["language_residualization_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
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
    stage_times["signed_graph_mining_seconds"] = time.perf_counter() - started
    audit = anchor_audit(anchors, repulsions, truth)
    (output / "anchors.json").write_text(
        json.dumps({"positive_edges": anchors, "negative_edges": repulsions, **audit}, indent=2),
        encoding="utf-8",
    )
    if not audit["graph_sufficient"]:
        stage_times["end_to_end_task_seconds"] = time.perf_counter() - task_started
        (output / "stage-timings.json").write_text(
            json.dumps(stage_times, indent=2), encoding="utf-8"
        )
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
        print(f"Abstaining under locked support rule: {audit}", flush=True)
        return
    if args.prepare_only:
        (output / "prepared.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("Prepared task inputs; --prepare-only set, no methods run.", flush=True)
        return

    records: list[dict[str, object]] = []
    for seed in args.seeds:
        seed_everything(seed)
        methods: list[tuple[str, np.ndarray, float, float | None]] = []
        runtimes: dict[str, float] = {}
        evaluations: dict[str, int] = {}

        started = time.perf_counter()
        labels, internal = kmeans_silhouette(centered, args.k_min, args.k_max, seed)
        runtimes["centered_embedding_kmeans_silhouette"] = time.perf_counter() - started
        methods.append(("centered_embedding_kmeans_silhouette", labels, internal, None))

        started = time.perf_counter()
        labels = KMeans(n_clusters=true_k, n_init=30, random_state=seed).fit_predict(centered)
        runtimes["centered_embedding_oracle_k"] = time.perf_counter() - started
        methods.append(
            ("centered_embedding_oracle_k", labels, safe_silhouette(centered, labels), None)
        )

        started = time.perf_counter()
        labels, internal, _ = signed_consensus_kmeans(
            centered, anchors, repulsions, args.k_min, args.k_max, seed
        )
        runtimes["signed_consensus_kmeans"] = time.perf_counter() - started
        methods.append(("signed_consensus_kmeans", labels, internal, None))

        for name, search_class in [
            ("lba_sba_prototype_bees", LBAPrototypeBees),
            ("matched_evolutionary", MatchedEvolutionarySearch),
        ]:
            started = time.perf_counter()
            search = search_class(
                centered,
                anchors,
                repulsions,
                args.k_min,
                args.k_max,
                seed,
                args.population,
                args.budget,
                args.perturbations,
            )
            winner = search.run()
            runtimes[name] = time.perf_counter() - started
            evaluations[name] = search.evaluations
            methods.append((name, winner.labels, 1.0 - winner.objectives[0], winner.stability))
            save_archive(output / f"pareto-archive-{name}-seed{seed}.csv", search.archive)

        for method, labels, internal, stability in methods:
            records.append(
                {
                    "seed": seed,
                    "method": method,
                    "silhouette": internal,
                    "runtime_seconds": runtimes[method],
                    "objective_evaluations": evaluations.get(method, np.nan),
                    "within_topic_language_nmi": within_topic_language_nmi(
                        labels, truth, languages
                    ),
                    **cluster_metrics(labels, truth, languages, true_k, stability),
                    **audit,
                }
            )
            pd.DataFrame(
                {
                    "source_id": data.source_id,
                    "language": languages,
                    "gold_topic": truth,
                    "predicted_cluster": labels,
                }
            ).to_csv(output / f"assignments-{method}-seed{seed}.csv", index=False)
        pd.DataFrame(records).to_csv(output / "runs.checkpoint.csv", index=False)
        print(f"Finished XGLUE seed {seed}", flush=True)

    runs = pd.DataFrame(records)
    runs.to_csv(output / "runs.csv", index=False)
    summary = (
        runs.groupby("method")
        .agg(
            v_measure_mean=("v_measure", "mean"),
            ari_mean=("ari", "mean"),
            k_error_mean=("k_error", "mean"),
            selected_k_median=("selected_k", "median"),
            language_nmi_mean=("language_nmi", "mean"),
            within_topic_language_nmi_mean=("within_topic_language_nmi", "mean"),
            stability_mean=("stability_ari", "mean"),
            runtime_mean_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output / "summary.csv", index=False)
    stage_times["end_to_end_task_seconds"] = time.perf_counter() - task_started
    stage_times["rows"] = len(data)
    stage_times["positive_edges"] = len(anchors)
    stage_times["negative_edges"] = len(repulsions)
    (output / "stage-timings.json").write_text(
        json.dumps(stage_times, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

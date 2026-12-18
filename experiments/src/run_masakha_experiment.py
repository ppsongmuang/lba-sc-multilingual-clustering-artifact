from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from run_experiment import (
    EXP_ROOT,
    LBAPrototypeBees,
    MatchedEvolutionarySearch,
    anchor_audit,
    anchor_component_kmeans,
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


def load_masakha(
    languages: list[str], topic_count: int, per_topic_language: int, seed: int
) -> tuple[pd.DataFrame, list[str]]:
    frames = {}
    for language in languages:
        dataset = load_dataset(
            "mteb/masakhanews",
            language,
            split="test",
            cache_dir=str(EXP_ROOT / "cache" / "datasets"),
        )
        frame = dataset.to_pandas().copy()
        frame["language"] = language
        frame = frame.dropna(subset=["category", "headline", "text"])
        frame["source_id"] = [
            hashlib.sha256(f"{headline}\n{text}".encode("utf-8")).hexdigest()
            for headline, text in zip(frame.headline.astype(str), frame.text.astype(str))
        ]
        frames[language] = frame.drop_duplicates("source_id")
    common = set.intersection(*(set(frame.category.unique()) for frame in frames.values()))
    if len(common) < topic_count:
        raise ValueError(f"Only {len(common)} topics occur in every requested language")
    minimum_counts = {
        topic: min(
            int(frame.loc[frame.category == topic, "source_id"].nunique())
            for frame in frames.values()
        )
        for topic in common
    }
    eligible = [
        topic for topic in common if minimum_counts[topic] >= per_topic_language
    ]
    if len(eligible) < topic_count:
        raise ValueError(
            f"Only {len(eligible)} shared topics have at least {per_topic_language} "
            "content-disjoint candidates per language"
        )
    topics = sorted(eligible, key=lambda topic: (-minimum_counts[topic], topic))[:topic_count]
    rng = np.random.default_rng(seed)
    used_sources: set[str] = set()
    selected = []
    for topic in topics:
        for language in languages:
            candidates = frames[language][frames[language].category == topic].sample(
                frac=1.0, random_state=int(rng.integers(2**31 - 1))
            )
            keep = []
            for index, row in candidates.iterrows():
                source_id = str(row.source_id)
                if source_id in used_sources:
                    continue
                keep.append(index)
                used_sources.add(source_id)
                if len(keep) == per_topic_language:
                    break
            if len(keep) != per_topic_language:
                raise ValueError(f"Insufficient content-disjoint rows for {topic}/{language}")
            selected.append(candidates.loc[keep])
    result = pd.concat(selected, ignore_index=True)
    result["document"] = (result.headline.astype(str) + ". " + result.text.astype(str)).str.strip()
    label_map = {topic: index for index, topic in enumerate(topics)}
    result["label"] = result.category.map(label_map).astype(int)
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert not result.source_id.duplicated().any()
    return result, topics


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
    parser = argparse.ArgumentParser(description="MasakhaNEWS external-validation experiment")
    parser.add_argument("--languages", nargs="+", default=["hau", "som", "swa"])
    parser.add_argument("--topics", type=int, default=5)
    parser.add_argument("--per-topic-language", type=int, default=10)
    parser.add_argument("--data-seed", type=int, default=2027)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=20)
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
    parser.add_argument(
        "--force-insufficient",
        action="store_true",
        help=(
            "Exploratory diagnostic only: continue when the locked signed-graph "
            "support rule would abstain. Forced runs must never be pooled with "
            "confirmatory results."
        ),
    )
    parser.add_argument(
        "--diagnostic-core-only",
        action="store_true",
        help=(
            "Run only centered silhouette, signed-consensus K-means, and LBA-SBA. "
            "This is intended for the post-lock coverage-risk audit."
        ),
    )
    parser.add_argument("--output", default=str(EXP_ROOT / "results" / "masakha-pilot"))
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output.resolve())
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Loading MasakhaNEWS test splits and enforcing content-hash disjointness...", flush=True)
    data, topic_names = load_masakha(
        args.languages, args.topics, args.per_topic_language, args.data_seed
    )
    data[["source_id", "url", "language", "category", "label"]].to_csv(
        output / "manifest.csv", index=False
    )
    texts = data.document.astype(str).tolist()
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    (output / "dataset.json").write_text(
        json.dumps(
            {
                "source": "mteb/masakhanews",
                "split": "test",
                "rows": len(data),
                "languages": args.languages,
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
    primary = encode_texts(texts, args.primary_model, "query: ", f"{key}-primary", args.batch_size)
    secondary = encode_texts(texts, args.secondary_model, "", f"{key}-secondary", args.batch_size)
    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    true_k = len(topic_names)
    centered = residualize_language_centroids(primary, languages)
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
    print(f"Graph audit: {audit}", flush=True)
    if not audit["graph_sufficient"] and not args.force_insufficient:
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
    if not audit["graph_sufficient"]:
        (output / "forced-diagnostic.json").write_text(
            json.dumps(
                {
                    "status": "post-lock exploratory forced output",
                    "warning": "The locked deployment rule would abstain on this task.",
                    **audit,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    tfidf = normalize(
        TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True
        ).fit_transform(texts)
    )

    records = []
    for seed in args.seeds:
        seed_everything(seed)
        methods = []
        runtimes = {}
        evaluations = {}
        geometry_methods = [
            ("tfidf_kmeans_silhouette", tfidf),
            ("embedding_kmeans_silhouette", primary),
            ("centered_embedding_kmeans_silhouette", centered),
        ]
        if args.diagnostic_core_only:
            geometry_methods = [("centered_embedding_kmeans_silhouette", centered)]
        for name, matrix in geometry_methods:
            started = time.perf_counter()
            labels, internal = kmeans_silhouette(matrix, args.k_min, args.k_max, seed)
            runtimes[name] = time.perf_counter() - started
            methods.append((name, labels, internal, None))
        if not args.diagnostic_core_only:
            started = time.perf_counter()
            labels = KMeans(n_clusters=true_k, n_init=30, random_state=seed).fit_predict(centered)
            methods.append(
                ("centered_embedding_oracle_k", labels, safe_silhouette(centered, labels), None)
            )
            runtimes["centered_embedding_oracle_k"] = time.perf_counter() - started
            started = time.perf_counter()
            labels, internal = anchor_component_kmeans(
                centered, anchors, args.k_min, args.k_max, seed
            )
            methods.append(("same_anchor_component_kmeans", labels, internal, None))
            runtimes["same_anchor_component_kmeans"] = time.perf_counter() - started
        started = time.perf_counter()
        labels, internal, _ = signed_consensus_kmeans(
            centered, anchors, repulsions, args.k_min, args.k_max, seed
        )
        methods.append(("signed_consensus_kmeans", labels, internal, None))
        runtimes["signed_consensus_kmeans"] = time.perf_counter() - started
        search_methods = [("lba_sba_prototype_bees", LBAPrototypeBees)]
        if not args.diagnostic_core_only:
            search_methods.append(("matched_evolutionary", MatchedEvolutionarySearch))
        for name, search_class in search_methods:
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
            stability_mean=("stability_ari", "mean"),
            runtime_mean_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output / "summary.csv", index=False)
    (output / "summary.tex").write_text(
        summary.to_latex(index=False, float_format=lambda value: f"{value:.3f}"), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

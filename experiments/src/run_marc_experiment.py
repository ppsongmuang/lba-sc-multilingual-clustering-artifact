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


DEFAULT_LANGUAGES = ["en", "de", "es", "fr", "ja", "zh"]


def load_marc(
    languages: list[str],
    categories: int,
    per_category_language: int,
    seed: int,
    category_names: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    dataset = load_dataset(
        "goosmanlei/amazon_reviews_multi",
        "all_languages",
        split="validation",
        cache_dir=str(EXP_ROOT / "cache" / "datasets"),
    )
    frame = dataset.to_pandas()
    frame = frame[frame.language.isin(languages)].copy()
    frame = frame.dropna(
        subset=["review_body", "review_title", "product_category", "product_id", "reviewer_id"]
    )
    counts = (
        frame.groupby(["product_category", "language"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=languages, fill_value=0)
    )
    eligible = counts[counts.min(axis=1) >= per_category_language]
    if category_names is not None:
        missing = sorted(set(category_names) - set(eligible.index))
        if missing:
            raise ValueError(f"Categories lack enough records in every language: {missing}")
        selected_categories = category_names
        categories = len(category_names)
    elif len(eligible) < categories:
        raise ValueError(
            f"Only {len(eligible)} categories have {per_category_language} records in every language"
        )
    else:
        selected_categories = (
            eligible.min(axis=1).sort_values(ascending=False).head(categories).index.tolist()
        )
    rng = np.random.default_rng(seed)
    selected = []
    used_products: set[str] = set()
    used_reviewers: set[str] = set()
    for category in selected_categories:
        for language in languages:
            candidates = frame[
                (frame.product_category == category) & (frame.language == language)
            ].sample(frac=1.0, random_state=int(rng.integers(2**31 - 1)))
            keep = []
            for index, row in candidates.iterrows():
                product = str(row.product_id)
                reviewer = str(row.reviewer_id)
                if product in used_products or reviewer in used_reviewers:
                    continue
                keep.append(index)
                used_products.add(product)
                used_reviewers.add(reviewer)
                if len(keep) == per_category_language:
                    break
            if len(keep) != per_category_language:
                raise ValueError(f"Insufficient group-disjoint rows for {category}/{language}")
            selected.append(frame.loc[keep])
    result = pd.concat(selected, ignore_index=True)
    result["text"] = (result.review_title.astype(str) + ". " + result.review_body.astype(str)).str.strip()
    label_map = {category: index for index, category in enumerate(selected_categories)}
    result["label"] = result.product_category.map(label_map).astype(int)
    result = result.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert not result.product_id.duplicated().any()
    assert not result.reviewer_id.duplicated().any()
    return result, selected_categories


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
    parser = argparse.ArgumentParser(description="MARC external-validity experiment")
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    parser.add_argument("--categories", type=int, default=5)
    parser.add_argument(
        "--category-names",
        nargs="+",
        help="Optional explicit product categories; overrides --categories.",
    )
    parser.add_argument("--per-category-language", type=int, default=12)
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
    parser.add_argument("--output", default=str(EXP_ROOT / "results" / "marc-pilot"))
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["output"] = str(output.resolve())
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Loading MARC validation split and enforcing product/reviewer disjointness...", flush=True)
    data, category_names = load_marc(
        args.languages,
        args.categories,
        args.per_category_language,
        args.data_seed,
        args.category_names,
    )
    true_k = len(category_names)
    manifest = data[
        ["review_id", "product_id", "reviewer_id", "language", "product_category", "label"]
    ].copy()
    manifest.to_csv(output / "manifest.csv", index=False)
    texts = data.text.astype(str).tolist()
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    (output / "dataset.json").write_text(
        json.dumps(
            {
                "source": "goosmanlei/amazon_reviews_multi",
                "split": "validation",
                "rows": len(data),
                "languages": args.languages,
                "categories": category_names,
                "product_disjoint": True,
                "reviewer_disjoint": True,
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
    if not anchors or not repulsions:
        raise RuntimeError("Signed graph is empty; record this task as an abstention")
    audit = anchor_audit(anchors, repulsions, truth)
    (output / "anchors.json").write_text(
        json.dumps({"positive_edges": anchors, "negative_edges": repulsions, **audit}, indent=2),
        encoding="utf-8",
    )
    if not audit["graph_sufficient"]:
        (output / "abstention.json").write_text(
            json.dumps({"reason": "insufficient_signed_graph", **audit}, indent=2),
            encoding="utf-8",
        )
        print("Abstaining: signed graph does not satisfy the locked support rule.", flush=True)
        return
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

        for name, matrix in [
            ("tfidf_kmeans_silhouette", tfidf),
            ("embedding_kmeans_silhouette", primary),
            ("centered_embedding_kmeans_silhouette", centered),
        ]:
            started = time.perf_counter()
            labels, internal = kmeans_silhouette(matrix, args.k_min, args.k_max, seed)
            runtimes[name] = time.perf_counter() - started
            methods.append((name, labels, internal, None))

        started = time.perf_counter()
        labels = KMeans(n_clusters=true_k, n_init=30, random_state=seed).fit_predict(centered)
        methods.append(("centered_embedding_oracle_k", labels, safe_silhouette(centered, labels), None))
        runtimes["centered_embedding_oracle_k"] = time.perf_counter() - started

        started = time.perf_counter()
        labels, internal = anchor_component_kmeans(centered, anchors, args.k_min, args.k_max, seed)
        methods.append(("same_anchor_component_kmeans", labels, internal, None))
        runtimes["same_anchor_component_kmeans"] = time.perf_counter() - started

        started = time.perf_counter()
        labels, internal, _ = signed_consensus_kmeans(
            centered, anchors, repulsions, args.k_min, args.k_max, seed
        )
        methods.append(("signed_consensus_kmeans", labels, internal, None))
        runtimes["signed_consensus_kmeans"] = time.perf_counter() - started

        searches = [
            ("lba_sba_prototype_bees", LBAPrototypeBees),
            ("matched_evolutionary", MatchedEvolutionarySearch),
        ]
        for name, search_class in searches:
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
                    "review_id": data.review_id,
                    "language": languages,
                    "gold_category": truth,
                    "predicted_cluster": labels,
                }
            ).to_csv(output / f"assignments-{method}-seed{seed}.csv", index=False)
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

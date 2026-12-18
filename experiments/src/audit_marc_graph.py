from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from run_experiment import (
    EXP_ROOT,
    anchor_audit,
    encode_texts,
    mine_consensus_anchors,
    mine_consensus_repulsions,
    stable_key,
)
from run_marc_experiment import load_marc


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune MARC graph only on development languages")
    parser.add_argument("--languages", nargs="+", default=["en", "de", "es"])
    parser.add_argument("--categories", type=int, default=5)
    parser.add_argument("--per-category-language", type=int, default=10)
    parser.add_argument("--data-seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, default=EXP_ROOT / "results" / "marc-graph-audit.csv")
    args = parser.parse_args()

    data, _ = load_marc(args.languages, args.categories, args.per_category_language, args.data_seed)
    texts = data.text.astype(str).tolist()
    text_hash = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    primary_model = "intfloat/multilingual-e5-small"
    secondary_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    key = stable_key(
        {"dataset": text_hash, "primary": primary_model, "secondary": secondary_model}
    )
    primary = encode_texts(texts, primary_model, "query: ", f"{key}-primary", 24)
    secondary = encode_texts(texts, secondary_model, "", f"{key}-secondary", 24)
    languages = data.language.to_numpy()
    truth = data.label.to_numpy(dtype=int)
    rows = []
    for neighbor_count in [2, 3, 5, 8, 10]:
        for threshold in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
            anchors = mine_consensus_anchors(
                primary,
                secondary,
                languages,
                neighbor_count,
                threshold,
                10,
                60,
            )
            repulsions = mine_consensus_repulsions(
                primary, secondary, languages, 20, 10, 60
            )
            audit = anchor_audit(anchors, repulsions, truth)
            rows.append({"anchor_r": neighbor_count, "threshold": threshold, **audit})
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(
        result.sort_values(["anchor_precision", "anchor_coverage"], ascending=False)
        .head(15)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Post hoc sensitivity of the SIB-200 confirmatory effect to development-language overlap.

The executed SIB-200 development task mixed English, Thai, Indonesian and Vietnamese.
This script reports (i) paired benefits on tasks whose only development language is Thai
and (ii) the rank correlation between benefit and the development-language document share.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1] / "results" / "sib-confirmatory-journal-v1"
DEV = {"eng_Latn", "tha_Thai", "ind_Latn", "vie_Latn", "fra_Latn", "deu_Latn", "spa_Latn"}
LBA = "lba_sba_prototype_bees"


def main() -> None:
    manifest = json.loads((ROOT / "task-manifest.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"] if isinstance(manifest, dict) and "tasks" in manifest else manifest
    languages, share = {}, {}
    for task in tasks:
        tid = task.get("task_id") or task.get("id") or task.get("name")
        langs = task["languages"]
        counts = task.get("language_counts", [1] * len(langs))
        languages[tid] = set(langs)
        share[tid] = sum(c for l, c in zip(langs, counts) if l in DEV) / sum(counts)
    medians = pd.read_csv(ROOT / "task-medians.csv")
    pivot = medians.pivot_table(index="task_id", columns="method", values=["v_measure", "k_error"])
    thai_only = pd.Series({t: (languages[t] & DEV) == {"tha_Thai"} for t in pivot.index})
    rng = np.random.default_rng(0)
    rows = []
    for comparator in ["centered_embedding_kmeans_silhouette", "signed_consensus_kmeans", "matched_evolutionary"]:
        diff = pivot["v_measure"][LBA] - pivot["v_measure"][comparator]
        k_gain = pivot["k_error"][comparator] - pivot["k_error"][LBA]
        for subset, mask in [("all", pd.Series(True, index=pivot.index)), ("thai_only_overlap", thai_only)]:
            d = diff[mask].to_numpy()
            boot = [np.median(rng.choice(d, len(d))) for _ in range(10000)]
            rows.append({
                "comparator": comparator, "subset": subset, "tasks": len(d),
                "median_v_benefit": np.median(d), "ci_low": np.percentile(boot, 2.5),
                "ci_high": np.percentile(boot, 97.5), "wins": int((d > 0).sum()),
                "losses": int((d < 0).sum()), "median_k_error_gain": float(k_gain[mask].median()),
            })
        if comparator.startswith("centered"):
            rho = spearmanr(pd.Series(share).reindex(pivot.index), diff)
            print(f"Spearman(dev share, V benefit vs centered) rho={rho.statistic:.3f} p={rho.pvalue:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "dev-overlap-sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

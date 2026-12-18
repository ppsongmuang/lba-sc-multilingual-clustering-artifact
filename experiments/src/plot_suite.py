from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {
    "centered_embedding_kmeans_silhouette": "Centered silhouette",
    "signed_consensus_kmeans": "Signed K-means",
    "matched_evolutionary": "Matched evolutionary",
    "lba_sba_prototype_bees": "LBA-SBA",
}
COLORS = {
    "centered_embedding_kmeans_silhouette": "#7f7f7f",
    "signed_consensus_kmeans": "#2ca02c",
    "matched_evolutionary": "#ff7f0e",
    "lba_sba_prototype_bees": "#1f77b4",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create journal figures from task-level results")
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    data = pd.read_csv(args.suite / "task-medians.csv")
    methods = [method for method in LABELS if method in set(data.method)]
    target = "lba_sba_prototype_bees"
    pivot_v = data.pivot(index="task_id", columns="method", values="v_measure").dropna(
        subset=[target]
    )
    order = (pivot_v[target] - pivot_v["centered_embedding_kmeans_silhouette"]).sort_values().index

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05), constrained_layout=True)

    ax = axes[0]
    x = np.arange(len(order))
    for comparator in [
        "centered_embedding_kmeans_silhouette",
        "signed_consensus_kmeans",
        "matched_evolutionary",
    ]:
        paired = pivot_v.loc[order, target] - pivot_v.loc[order, comparator]
        ax.plot(x, paired, marker="o", markersize=2.5, linewidth=1.0,
                label=f"vs. {LABELS[comparator]}", color=COLORS[comparator])
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Confirmatory task (sorted)")
    ax.set_ylabel(r"$\Delta$ topic V-measure")
    ax.set_title("(a) Task-level benefit of LBA-SBA")
    ax.legend(frameon=False, fontsize=6.8)

    for ax, metric, title, ylabel in [
        (axes[1], "k_error", "(b) Automatic-$K$ error", r"$|\hat K-K^*|$"),
        (axes[2], "language_nmi", "(c) Language leakage", "Language NMI"),
    ]:
        arrays = [data.loc[data.method == method, metric].dropna().to_numpy() for method in methods]
        box = ax.boxplot(arrays, patch_artist=True, showfliers=False, widths=0.65)
        for patch, method in zip(box["boxes"], methods):
            patch.set_facecolor(COLORS[method])
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels([LABELS[method] for method in methods], rotation=28, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linewidth=0.35, alpha=0.45)

    output = args.output or args.suite / "journal-task-results.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()

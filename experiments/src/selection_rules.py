"""Automatic-K selection rules compared in protocol b2-selection-rule-v1.

Every rule receives the same candidate set (the final LBA-SC Pareto archive, or
the per-K candidates of signed-consensus K-means) and returns one candidate. No
rule reads gold labels. ``plateau`` with tau=0.02 and z=1.645 is the locked rule
and reproduces ``PrototypeSearchBase.select_final`` and ``signed_consensus_kmeans``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from run_experiment import paired_signed_noninferior


@dataclass
class Cand:
    k: int
    labels: np.ndarray
    semantic: float  # 1 - silhouette
    stability_loss: float
    signed_loss: float  # 1 - signed agreement


LOCKED_TAU = 0.02
LOCKED_Z = 1.645
TAUS = [0.0, 0.01, 0.02, 0.04]
ZS = [1.28, 1.645, 2.33]
REPULSION_MS = [1, 2, 3, 5]


def best_candidate(cands: list[Cand]) -> Cand:
    return max(cands, key=lambda c: (1.0 - c.signed_loss, 1.0 - c.semantic))


def _tiebreak(cands: list[Cand]) -> Cand:
    return min(cands, key=lambda c: (c.semantic, c.stability_loss))


def plateau_eligible(cands, anchors, repulsions, tau, z) -> tuple[Cand, list[Cand]]:
    best = best_candidate(cands)
    eligible = [
        c for c in cands if paired_signed_noninferior(c.labels, best.labels, anchors, repulsions, tau, z)
    ]
    return best, eligible


def plateau(cands, anchors, repulsions, tau=LOCKED_TAU, z=LOCKED_Z) -> Cand:
    _, eligible = plateau_eligible(cands, anchors, repulsions, tau, z)
    minimum = min(c.k for c in eligible)
    return _tiebreak([c for c in eligible if c.k == minimum])


def largest_k_plateau(cands, anchors, repulsions, tau=LOCKED_TAU, z=LOCKED_Z) -> Cand:
    _, eligible = plateau_eligible(cands, anchors, repulsions, tau, z)
    maximum = max(c.k for c in eligible)
    return _tiebreak([c for c in eligible if c.k == maximum])


def pareto_knee(cands, anchors, repulsions) -> Cand:
    """Kneedle point of the lower envelope of signed loss against K.

    For each observed K keep the lowest signed loss; scale K and loss to [0, 1];
    choose the K whose scaled loss lies furthest below the chord joining the
    smallest-K and largest-K envelope points (ties: smaller K). Within that K the
    candidate with the best signed agreement, then silhouette, is returned.
    """
    ks = sorted({c.k for c in cands})
    if len(ks) < 3:
        return plateau(cands, anchors, repulsions)
    envelope = np.array([min(c.signed_loss for c in cands if c.k == k) for k in ks])
    kx = (np.array(ks, dtype=float) - ks[0]) / max(ks[-1] - ks[0], 1)
    span = envelope.max() - envelope.min()
    if span <= 1e-12:
        return plateau(cands, anchors, repulsions)
    ly = (envelope - envelope.min()) / span
    chord = ly[0] + (ly[-1] - ly[0]) * kx
    gap = chord - ly
    knee_k = ks[int(np.argmax(gap))]
    return best_candidate([c for c in cands if c.k == knee_k])


def merged_pair_repulsions(candidate: Cand, best: Cand, repulsions) -> int:
    """Largest number of repulsion edges joining two best-clusters that ``candidate`` merges."""
    best_ids = np.unique(best.labels)
    mapping = {}
    for cluster in best_ids:
        members = candidate.labels[best.labels == cluster]
        values, counts = np.unique(members, return_counts=True)
        mapping[int(cluster)] = int(values[np.argmax(counts)])
    counts: dict[tuple[int, int], int] = {}
    for i, j in repulsions:
        a, b = int(best.labels[i]), int(best.labels[j])
        if a == b or mapping[a] != mapping[b]:
            continue
        key = (min(a, b), max(a, b))
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) if counts else 0


def repulsion_test(cands, anchors, repulsions, m: int, tau=LOCKED_TAU, z=LOCKED_Z) -> Cand:
    """Locked plateau, but reject any candidate that merges two clusters of the
    best candidate joined by at least ``m`` repulsion edges."""
    best, eligible = plateau_eligible(cands, anchors, repulsions, tau, z)
    passing = [c for c in eligible if merged_pair_repulsions(c, best, repulsions) < m]
    if not passing:
        passing = [best]
    minimum = min(c.k for c in passing)
    return _tiebreak([c for c in passing if c.k == minimum])


def rule_table() -> dict[str, callable]:
    rules: dict[str, callable] = {}
    for tau in TAUS:
        for z in ZS:
            rules[f"plateau_tau{tau:g}_z{z:g}"] = (
                lambda c, a, r, tau=tau, z=z: plateau(c, a, r, tau, z)
            )
    rules["largest_k_plateau"] = lambda c, a, r: largest_k_plateau(c, a, r)
    rules["pareto_knee"] = lambda c, a, r: pareto_knee(c, a, r)
    for m in REPULSION_MS:
        rules[f"repulsion_test_m{m}"] = lambda c, a, r, m=m: repulsion_test(c, a, r, m)
    return rules


LOCKED_RULE = f"plateau_tau{LOCKED_TAU:g}_z{LOCKED_Z:g}"

# Post-lock support-threshold audit

Freeze date: 2026-10-27, before forced low-support outcomes were generated.

## Purpose and status

This analysis evaluates the operating characteristics of the already locked
MasakhaNEWS graph-support abstention rule. It is exploratory and cannot alter the
confirmatory SIB-200 claims, the locked threshold, or the status of any natural
task. Forced outputs are counterfactual diagnostics: the deployable system still
abstains whenever either graph sign has fewer than `max(10, ceil(0.05*N))` edges
or touches fewer than 10% of documents.

## Tasks and information boundary

All 14 entries in the immutable `masakha-journal-suite-v1` manifest are retained.
The seven supported tasks reuse their frozen five-seed outputs. The seven
abstained tasks are run only for this audit, using the same cached embeddings,
signed edges, five seeds, population 20, and 400 objective evaluations. Topic
labels are unavailable to the search and are read only after a partition has
been produced.

## Methods

The audit compares three prespecified methods: centered-embedding silhouette
selection, signed-consensus K-means, and LBA-SBA. The support margin is the minimum
of four ratios: positive-edge count to its locked minimum, negative-edge count to
its locked minimum, attraction coverage to 0.10, and repulsion coverage to 0.10.
Threshold multipliers are fixed at 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, and 2. The
multiplier 1 is the deployed rule.

## Outcomes

For each threshold and method, the audit reports task coverage, median topic risk
(`1 - V-measure`), median V-measure, ARI, absolute K error, and language NMI.
Random seeds are repeated measurements; each task contributes one median. No
threshold is selected by these outcomes, and forced low-support outputs cannot be
reclassified as successful transfer evidence.

# LBA-SC: language-bias-aware signed-consensus clustering — code and result data

Public research artifact for the paper on automatic-K multilingual document
clustering with language residualization, a cross-encoder signed (attraction /
repulsion) consensus graph, a signed noninferiority plateau for choosing K, and a
Bees-algorithm search (LBA-SBA) compared with a matched evolutionary control.

**Author:** Pokpong Songmuang, Thammasat University — ORCID [0000-0002-4831-686X](https://orcid.org/0000-0002-4831-686X)

## Contents

| Path | What it holds |
|---|---|
| `experiments/src/` | All experiment, analysis and table scripts (Python 3.12) |
| `experiments/protocol/`, `experiments/protocols/` | Time-stamped locked protocols, task manifests and append-only deviation logs |
| `experiments/results/` | Per-task configs, dataset hashes, document-ID manifests, signed graphs, per-seed metrics, per-document cluster assignments, Pareto archives, summaries and inference tables |
| `DATASETS.md` | Upstream datasets and what is (not) redistributed |

No third-party document text, Hugging Face cache, embedding cache or model weight
is included. Manifests store dataset identifiers or SHA-256 content hashes; the
loaders rebuild every task deterministically from the public datasets
(`Davlan/sib200`, `mteb/masakhanews`, `SetFit/xglue_nc`, `goosmanlei/amazon_reviews_multi`).

## Reproducing

```powershell
pip install -r experiments/requirements.txt   # into an ASCII-only path on Windows
python experiments/src/run_sib_suite.py --phase confirmatory --seeds 0 1 2 3 4 --budget 400 --population 20 --jobs 2 --output experiments/results/sib-confirmatory-journal-v1
python experiments/src/analyze_suite.py experiments/results/sib-confirmatory-journal-v1
```

See `experiments/README.md` for every suite (SIB-200 confirmatory, MasakhaNEWS,
XGLUE prospective, sensitivity and encoder panels). Post-lock completeness
experiments B1–B6 are pre-registered in `experiments/protocols/b1-*.json`,
`b2-*.json` and `b3-b6-*.json`; their outputs are added under
`experiments/results/` as they complete, and are always labelled post-lock.

All six blocks are complete: `sib-replication-b1-v1` (B1), `b2-selection-rule-v1` (B2),
`b3-autok-baselines-v1` (B3) and `postlock-variants-v1/{B4,B5,B6}`. Paired task-level
analyses are produced by `experiments/src/analyze_postlock.py`; execution notes (including
the Linux cloud rerun of B3-B6 with hash-verified datasets) are in
`experiments/protocols/b3-b6-postlock-v1-deviations.jsonl`.

## Related work by the author

- P. Songmuang and M. Ueno, "Bees Algorithm for Construction of Multiple Test Forms in E-Testing," *IEEE Trans. Learning Technologies* 4(3):209–221, 2011. doi:10.1109/TLT.2010.29
- P. Songmuang and V. Luantangsrisuk, "Comparison of Document Clustering Methods Based on Bees Algorithm and Firefly Algorithm Using Thai Documents," Springer AISC, 2018, pp. 88–96. doi:10.1007/978-3-319-70016-8_8
- K. Chungnoy, T. Tanantong and P. Songmuang, "Bee-inspired knowledge transfer: synthesizing data for enhanced deep learning explainability," *IJEECS* 36(2):1052–1069, 2024. doi:10.11591/ijeecs.v36.i2.pp1052-1069
- K. Chungnoy, T. Tanantong and P. Songmuang, "Missing value imputation on gene expression data using bee-based algorithm to improve classification performance," *PLoS ONE* 19(8):e0305492, 2024. doi:10.1371/journal.pone.0305492
- K. Fuchimoto and P. Songmuang, "Review of automated parallel test form assembly," *Behaviormetrika* 53(2):769–803, 2026. doi:10.1007/s41237-026-00293-w

## Licence

Code: MIT (see `LICENSE`). Result tables and manifests are derived from the
upstream datasets and remain subject to their licences (SIB-200: CC BY-SA 4.0;
see `DATASETS.md`). Cite via `CITATION.cff`.

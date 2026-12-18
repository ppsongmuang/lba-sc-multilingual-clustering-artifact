# LBA-SBA experiments

This directory contains the reproducible development pipeline and the locked
multi-task protocol for the journal study. `results/pilot-v1` is the original
medoid diagnostic; `results/development-v2` evaluates the revised prototype search.
Neither directory is confirmatory evidence because its languages were visible during
method development.

## Pilot data

- Dataset: `Davlan/sib200`, CC BY-SA 4.0.
- Languages: English, Thai, Indonesian, and Vietnamese.
- Topics: all seven SIB-200 topics.
- Sampling: 12 documents per topic and language (336 documents total).
- Leakage control: every FLORES `index_id` occurs in only one language.
- Gold topic labels are read only by the evaluation code.

## Methods currently implemented

1. TF--IDF + silhouette-selected K-means.
2. Raw multilingual embedding + silhouette-selected K-means.
3. Language-centroid-residualized embedding + silhouette-selected K-means.
4. The same residualized embedding with oracle K (diagnostic upper reference).
5. Positive-anchor component K-means (same-information control).
6. Signed-consensus K-means, selecting K by balanced positive/negative edge satisfaction.
7. The failed variable-K medoid diagnostic retained as a negative implementation control.
8. Variable-K spherical-prototype LBA-SBA with split, merge, relocate, and swap moves.
9. A matched nondominated-sorting evolutionary search with the same information,
   initialization, mutation operators, and objective-evaluation budget.

The locked CPU configuration uses `intfloat/multilingual-e5-small` and
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Reproduction

Install `requirements.txt` into an ASCII-only directory on Windows. NumPy/OpenBLAS
may fail when its DLL is loaded from a path containing non-ASCII characters. Set
`LBA_PACKAGES` and `PYTHONPATH` to that directory, then run:

```powershell
$env:LBA_PACKAGES = 'C:\path\without-unicode\lba-runtime'
$env:PYTHONPATH = $env:LBA_PACKAGES
$env:HF_HOME = 'C:\path\to\project\experiments\cache\huggingface'
python src\run_experiment.py `
  --seeds 0 1 2 3 4 `
  --per-topic-language 12 `
  --budget 400 `
  --anchor-threshold 0.25 `
  --anchor-max-degree 10 `
  --repulsion-r 20 `
  --output results\pilot-v1
```

Every run writes the complete configuration, dataset hash, manifest, signed edge
audit, per-document assignments, Pareto archive, per-seed metrics, and aggregate
summary. Model and dataset downloads are cached below `experiments/cache`.

## Locked SIB-200 suite

`src/run_sib_suite.py` generates and executes task manifests. The development
manifest has 24 tasks; the confirmatory manifest has 36 tasks using Thai,
Vietnamese, Indonesian, Arabic, Swahili, Japanese, Turkish, and Russian only.

```powershell
python src\run_sib_suite.py --phase development --seeds 0 1 2 3 4
python src\run_sib_suite.py --phase confirmatory --seeds 0 1 2 3 4 `
  --budget 400 --population 20 --jobs 4 `
  --output results\sib-confirmatory-journal-v1
python src\run_geometry_baselines.py results\sib-confirmatory-journal-v1 --jobs 4
python src\analyze_suite.py results\sib-confirmatory-journal-v1
python src\plot_suite.py results\sib-confirmatory-journal-v1
```

The task manifests are already materialized under `protocol/`. The suite runner is
restartable: it reuses tasks whose `runs.csv` already exists and refreshes aggregate
task medians after every completed task.

## MARC external validation

`src/run_marc_experiment.py` reads the public Hugging Face mirror
`goosmanlei/amazon_reviews_multi`, samples categories shared by the requested
languages, and enforces globally unique product and reviewer identifiers.

```powershell
python src\run_marc_experiment.py --languages en de es fr ja zh `
  --categories 5 --per-category-language 12 --seeds 0 1 2 3 4
```

The upstream AWS-hosted copy is deprecated, so every run records the mirror name,
split, selected categories, and text hash. Review text is not redistributed.

MARC development results showed that coarse product categories are only weakly
recoverable from review text, even with oracle K. It is therefore retained as a
domain-mismatch stress test rather than the primary external-validity corpus.

## MasakhaNEWS natural-corpus validation

`src/run_masakha_experiment.py` samples exact-content-hash-disjoint articles from language-specific
MasakhaNEWS test splits and intersects the topic inventory across languages. The
executed Hausa--Somali--Swahili development task is in
`results/masakha-development-v1`.

```powershell
python src\run_masakha_experiment.py --languages hau som swa `
  --topics 5 --per-topic-language 10 --seeds 0 1 2 3 4 --budget 400
```

Under the current paired-edge selection rule, the corresponding five-seed means are
V=0.370 for centered silhouette, V=0.403 for signed-consensus K-means, V=0.408
for LBA-SBA, and V=0.410 for the matched evolutionary control. LBA-SBA has the
lowest mean K error (1.0), while the matched evolutionary control has the highest
V-measure; the paper reports both facts.

The 30-seed robustness check is `results/masakha-final-heldout-30seed-v2`
(Amharic, Lingala, and Rundi; three topics). LBA-SBA obtained mean V=0.807,
ARI=0.835, and mean K error 0.033, compared with V=0.660 and K error 1.0 for
centered silhouette. Signed K-means and the matched evolutionary control obtained
V=0.799 and V=0.804, respectively.

`src/run_masakha_suite.py` materializes 14 natural-corpus tasks. Eight locked
transfer tasks use Amharic--Lingala--Rundi and Nigerian Pidgin--chiShona. Six
explicitly post-lock robustness tasks use Igbo--Oromo--Luganda and
Yoruba--Tigrinya--isiXhosa; these groups are never relabeled as confirmatory
because earlier diagnostics had already opened them. Every sample is retained,
including graph-support abstentions. The suite is stored in
`results/masakha-journal-suite-v1`.

## Ablation and encoder-order sensitivity

`src/run_sensitivity_panel.py` selects six SIB-200 tasks spanning 3/5/7 topics,
2/4/8 languages, both prevalence regimes, and both data samples. It removes
residualization, attraction edges, repulsion edges, stability, split/merge moves,
and ranked Bees recruitment one at a time; an oracle-K diagnostic is also run.
The same panel swaps multilingual E5 and multilingual MiniLM as the primary
geometry while retaining cross-family graph agreement. These are labeled
post-lock sensitivity analyses. The original `sensitivity-panel-v1` used two seeds
and 120 evaluations. The prespecified expanded `sensitivity-panel-v2` uses five
seeds and the same 400-evaluation budget as the confirmatory suite to reduce Monte
Carlo uncertainty; it remains explanatory rather than confirmatory.

```powershell
python src\run_sensitivity_panel.py --seeds 0 1 2 3 4 --budget 400 `
  --output results\sensitivity-panel-v2
```

`src/run_third_encoder_panel.py` adds a separately frozen LaBSE family check on
the same six tasks. It runs both LaBSE-primary/E5-graph and E5-primary/LaBSE-graph,
retains graph-support failures, and uses five seeds with 400 evaluations. The
downloaded model weights remain outside the review artifact.

```powershell
python src\run_third_encoder_panel.py --seeds 0 1 2 3 4 --budget 400 `
  --output results\third-encoder-panel-v1
```

## Abstention coverage-risk audit

`src/run_support_audit.py` retains all 14 MasakhaNEWS tasks and reuses the seven
supported five-seed outputs. It forces diagnostic-only outputs for the seven tasks
that the locked system abstains on, then evaluates the prespecified support-margin
thresholds without retuning the deployed rule. Forced outputs are never pooled with
confirmatory evidence.

```powershell
python src\run_support_audit.py --seeds 0 1 2 3 4 --budget 400 --jobs 2
```

For a complete restartable run, use `reproduce_all.ps1`; add `-Quick` for a
one-seed smoke test. `src/build_reproducibility_artifact.py` creates a ZIP with
source, manifests, configurations, final tables, per-seed outputs, figures,
environment versions, and SHA-256 checksums while excluding model/data caches.

## Status

The 36-task locked SIB-200 suite is complete with no abstentions. LBA-SBA has
median V=0.501 versus 0.309 for centered silhouette, 0.475 for signed K-means,
and 0.483 for the matched evolutionary control; median K error is 1 versus 3 for
centered silhouette. The medoid optimizer remains explicitly labeled as failed.
The expanded natural suite is mixed: seven of 14 tasks complete and seven abstain,
and every outcome is retained rather than filtered. The manuscript and artifact are now structured as a journal study; author
metadata and a permanent public archive URL remain venue-dependent submission tasks.

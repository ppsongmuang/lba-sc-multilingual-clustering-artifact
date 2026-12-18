# LBA-SBA experimental lock

Lock date: 2026-10-25

## Scope

This lock applies to the SIB-200 unseen-language confirmatory suite and the MARC
external-validity suite. Earlier outputs under `results/pilot-v1`,
`results/development-v2`, and `results/development-v4` are development evidence and
must not be pooled with confirmatory tasks.

## Frozen method settings

- Primary pilot encoder: `intfloat/multilingual-e5-small`, query prefix `query: `.
- Independent graph encoder:
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Language correction: subtract the observed language centroid and restore the
  global centroid, followed by row normalization.
- Positive graph: mutual cross-language top-5 neighbors in both encoders,
  minimum weaker-view cosine 0.25.
- Negative graph: mutual cross-language bottom-20 neighbors in both encoders.
- Degree cap 10; per-language-pair quota 60 for each sign.
- Pre-search abstention: each sign must contain at least
  `max(10, ceil(0.05*N))` edges and touch at least 10% of documents.
- Search interval: K=2 through K=28 for SIB-200 and K=2 through K=20 for MARC.
- Three seeded 5% Bernoulli feature-mask perturbations.
- Population 20; objective-evaluation budget 400; archive cap 100.
- Prototype Bees recruitment: three signed-quality sites plus three unused
  crowding-diverse sites; five recruits for the first two sites and three for the
  remaining sites.
- Final selection: use a one-sided 95% paired noninferiority plateau over the exact
  signed-edge outcomes, with minimum tolerance 0.02; choose the smallest K, then
  semantic loss and stability loss.
- Five optimizer seeds per each of 36 factorial SIB-200 tasks. Seeds are repeated
  measurements; task medians are the inferential units. A 30-seed robustness run
  is reserved for the Amharic--Lingala--Rundi natural-corpus task.

## Confirmatory SIB-200 tasks

The immutable task list is `sib-confirmatory/task-manifest.json` (36 tasks). It
uses only Thai, Vietnamese, Indonesian, Arabic, Swahili, Japanese, Turkish, and
Russian. Factor levels are 3/5/7 topics, 2/4/8 languages, balanced/long-tailed
prevalence, and two independent document-sampling seeds. Source `index_id` values
are disjoint across languages within every task.

## Primary outcomes and inference

Topic V-measure is primary. ARI, absolute K error, perturbation ARI, language NMI,
fragmentation, runtime, and failures are secondary. Each method is summarized by
its median across five seeds for each SIB-200 task. Paired task-level median differences use
10,000 bootstrap draws and two-sided Wilcoxon signed-rank tests; Holm correction is
applied within each metric family. Failed/abstained tasks remain in the released
manifest and failure counts.

## Natural-corpus transfer

MasakhaNEWS is the primary natural-corpus validation source. Hausa, Somali, and
Swahili were the initial development languages. Failure-driven refinement also opened
Yorùbá--isiXhosa--Tigrinya and Igbo--Oromo--Luganda, and these groups remain development
evidence. The final robustness task uses Amharic--Lingala--Rundi. A supplementary
sample-sensitivity suite crosses that group and previously unopened Nigerian
Pidgin--chiShona with 3/4 topics and two document samples; topics are intersected
within a task and exact content hashes are disjoint. MARC is a domain-mismatch stress test because its
review text may not express the coarse product-category target. MARC results cannot
substitute for positive MasakhaNEWS replication, and weak oracle-K topic validity
must be reported rather than tuned away.

## Deviations

Any change after the first confirmatory task is executed must be added below before
rerunning and must be labeled exploratory in the paper.

- The prototype recruitment priority was fixed after `development-v4-final` and
  before any unseen-language SIB confirmatory task.
- MasakhaNEWS replaced MARC as the primary natural topic corpus after the MARC
  development diagnostic showed attraction precision 0.405 and oracle-K V-measure
  0.034. MARC remains a disclosed negative stress test; no MARC result was deleted.
- Yorùbá--isiXhosa--Tigrinya was reclassified as development after a repulsion-heavy
  graph (2 positive, 79 negative edges) caused median K=17 for a three-topic task.
  The support-based abstention rule was added before opening Igbo, Oromo, or Luganda.
- Igbo--Oromo--Luganda confirmed topic-validity gains but exposed K over-selection
  under sparse attraction evidence. It was reclassified as development, and the
  fixed 0.02 plateau was replaced first by an edge-count rule and then by the more
  efficient paired-edge noninferiority rule
  before any further language group is opened.
- Amharic--Lingala--Rundi was opened after the final lock. The graph passed support
  with 13 positive and 128 negative edges, both at post-hoc precision 1.0. Across
  five seeds, LBA-SBA achieved V=0.800, ARI=0.827, and zero K error; the matched
  evolutionary control achieved V=0.815. No method setting was changed afterward.
- Before running any confirmatory SIB-200 task, the replication allocation was
  changed from 30 seeds per task to five seeds across all 36 factorial tasks plus
  a 30-seed natural-corpus robustness run. This preserves the task, rather than
  the random restart, as the inferential unit while increasing factor coverage
  within the available compute budget. The change was made before inspecting any
  confirmatory SIB-200 outcome; the original 30-seed plan remains visible in version history.
- The planned 12 documents per topic--language cell was infeasible only for the
  seven-topic/eight-language balanced cell: its rarest topic has 83 shared source
  IDs, fewer than the 96 disjoint IDs required. The two affected tasks therefore
  use 10 per cell (560 documents); all other balanced cells retain 12. This
  feasibility correction was triggered by the loader before either affected task
  produced embeddings or outcomes and does not alter any method setting.

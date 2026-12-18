# Dataset and model retrieval notes

This project does not commit third-party document text, Hugging Face caches, embedding caches, or pretrained model weights. The exclusion keeps the repository reviewable and avoids republishing artifacts under terms that differ from this manuscript.

## Datasets

| Role | Upstream dataset | Local loader/output evidence |
|---|---|---|
| Locked multilingual factorial study | `Davlan/sib200` | SIB suite scripts, task manifests, dataset hashes, and per-document assignments |
| Natural-corpus transfer and abstention audit | `mteb/masakhanews` | Masakha suite scripts, exact-content-hash disjoint manifests, and retained abstentions |
| Prospective natural-news replication | `SetFit/xglue_nc` | Frozen protocol JSON, deviation log, manifests, hashes, and eight complete task outputs |
| Domain-mismatch stress test | `goosmanlei/amazon_reviews_multi` | MARC loader, sampled identifiers/hashes, and diagnostic outputs |

The source URLs are listed in the project `README.md`. Dataset loaders download the required splits on first execution and place them below `experiments/cache/`, which is excluded by `.gitignore`.

## Encoders

The experiment scripts retrieve the frozen multilingual sentence encoders named in the locked configurations, including multilingual E5, multilingual MiniLM, and LaBSE. Exact model identifiers and parameter settings are recorded in the committed configuration files and run summaries.

## What is committed instead of raw text

- frozen task and sampling protocols;
- document/sample identifiers where redistribution is appropriate;
- SHA-256 content and dataset hashes;
- complete algorithm configurations and random seeds;
- per-seed metrics and cluster assignments;
- aggregate tables, confidence intervals, figures, and support audits;
- a reproducibility ZIP containing the same review-safe evidence.

Users must comply with each upstream dataset and model license when reproducing the work.

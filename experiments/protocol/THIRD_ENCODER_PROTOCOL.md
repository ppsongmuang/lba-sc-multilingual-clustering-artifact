# Third-encoder family sensitivity protocol

Freeze date: 2026-10-27, before LaBSE panel embeddings or outcomes were generated.

The six tasks in the existing stratified sensitivity panel are reused. The frozen
third family is `sentence-transformers/LaBSE`, selected because it is a public
cross-lingual sentence encoder with broad language coverage and a training
objective distinct from multilingual E5. Two paired configurations are run:
LaBSE-primary/E5-graph and E5-primary/LaBSE-graph. Both views must reproduce every
signed edge; all graph thresholds, residualization, search operators, final
selection, population 20, five seeds, and 400-evaluation budget remain unchanged.

Every task is retained. A configuration that fails the locked graph-support rule
abstains and contributes to the reported failure count. Outcomes are task-median
V-measure, ARI, absolute K error, language NMI, and runtime. This is a post-lock
encoder-family sensitivity analysis, not a basis for replacing the confirmatory
E5-primary/MiniLM-graph configuration.

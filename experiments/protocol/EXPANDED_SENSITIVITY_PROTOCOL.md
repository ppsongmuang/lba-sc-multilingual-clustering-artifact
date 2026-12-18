# Expanded component and encoder-order sensitivity protocol

Freeze date: 2026-10-27, before the expanded-budget outputs were generated.

This post-lock analysis repeats the previously declared six-task stratified panel
with five optimizer seeds and the same 400-evaluation budget as the confirmatory
suite. The tasks, component removals, encoder pair, role reversal, initialization,
population size, objective functions, and final selection rule are unchanged from
`sensitivity-panel-v1`. The expanded panel reduces Monte Carlo uncertainty; it is
not confirmatory evidence and cannot replace the locked E5-primary configuration.

The component variants are full LBA-SBA, no language residualization,
attraction-only, repulsion-only, no perturbation-stability objective, no split or
merge moves, uniform rather than ranked recruitment, and oracle K. Encoder-order
sensitivity compares E5-primary/MiniLM-graph with MiniLM-primary/E5-graph.

Each task contributes its median over five seeds. Primary descriptive outcomes are
V-measure, ARI, absolute K error, and language NMI. Directional paired differences
are reported across the six tasks. Given the small number of tasks and post-lock
status, the analysis is interpreted as mechanism and robustness evidence rather
than a new significance claim.

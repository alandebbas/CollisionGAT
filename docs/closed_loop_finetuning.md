# Closed-loop swept fine-tuning

This package is deliberately development-only. It mines every CollisionGAT
forward pass made while running episode indices 0--4 of `synthetic_squares`
and `divided_world_1`, including repair candidates and mixed move/wait
revalidation states. By default the observer wraps the outer typed runtime:
its internal agent-only and obstacle-only forwards are recorded as one joint
proposal. The observer delegates the original forward result unchanged, so it
cannot change a controller decision. Every retained proposal is labelled
offline with the exact synchronous swept geometry.

The fine-tuning split is by episode: indices 0--3 train and index 4 validates
within each suite. Indices 5 and above are rejected by both the miner and the
loader. The output keeps the seven raw node features, four attention heads,
29,381 parameters, and per-receiver obstacle edges.

The generic trainer uses `pos_weight = negatives / positives`. That makes the
total weighted positive mass approximately equal to the total negative mass;
adding negatives also raises positive weight and can neutralize their intended
pressure. This pipeline instead uses fixed within-class node weights and first
averages positive and negative BCE independently for each graph view. Their
class weights are then combined, so the number of mined hard negatives cannot
swamp positive-class mass. A deterministic, hash-selected subset of whole
groups from the source generic **training** split is replayed as a separate
loss stream; validation, calibration, test, and unselected training groups are
never generated for replay. Calibration data remains separate and is used
only to fit each epoch's candidate thresholds.

Training batches are deterministically positive-stratified. Every closed-loop
update contains at least one graph with an exact agent/all positive. Every
paired generic replay batch covers each view that has positives in the replay
subset, including the obstacle view. All selected graphs are still visited;
positive anchors are repeated only when needed to satisfy these invariants.
Per-epoch batch membership hashes and anchor-repeat counts are recorded.

A positive-logit hinge further protects exact-positive scores. Epoch zero is
a valid candidate. For epoch zero and every trained epoch, fresh per-view
zero-false-negative thresholds are fit using only the source calibration
split; the resulting weight--threshold pair is then evaluated on the separate
mined development-validation episodes. Pair selection first requires the
source-baseline development recall, then minimizes development false
positives. The original mining thresholds are retained only as diagnostics.
The class weights, replay-stream weight, and replay group count are explicit
command-line options. Every chosen replay group, scene, proposal, and exact
label is hash-recorded in the output provenance.

The mining manifest records the source checkpoint and benchmark hashes, every
scenario and map hash, every unique proposal and exact-label hash, proposal
occurrences, and the complete data-usage declaration.

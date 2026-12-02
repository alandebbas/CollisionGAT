# Reproducibility

Run these commands from the project root after installing the dependencies in
the [README](../README.md). Generated files go in `outputs/`. The frozen
checkpoints and historical evidence are kept alongside the source.

The CPU verification environment used Python 3.11, PyTorch 2.7.0, PyTorch
Geometric 2.8.0, NumPy 1.26.0, NetworkX 3.4.2, Matplotlib 3.8.0, and Pillow
10.0.1.

## Stand-alone classifiers

```bash
python -m scripts.evaluate_frozen_grid --output outputs/grid_classifier.json
python -m scripts.evaluate_frozen_continuous_swept --output outputs/continuous_classifier
```

The grid command regenerates the post-repair acceptance partition from the
seed in the grid checkpoint, verifies its scenario fingerprints, and scores
the locked full-or-obstacle gate at the controller’s zero-FN calibration
anchors. The earlier training report also contains a separate, more
conservative threshold configuration, with its own metrics.

The continuous command regenerates the 100 scenario groups and checks their
scene and proposal hashes against the bundled development hash exports before
running inference. It emits per-agent decisions, confusion counts, and
world-group bootstrap intervals. The 100 worlds in this stand-alone classifier
test are distinct from the 100 controller rollouts.

| Record | Evidence |
| --- | --- |
| Continuous classifier | [Metrics](../evidence/continuous/classifier_metrics.json), [dataset manifest](../evidence/continuous/classifier_dataset_manifest.json), [overlap audit](../evidence/continuous/classifier_overlap_audit.json) |
| Grid classifier | [Metrics and acceptance fingerprint](../evidence/discrete/classifier_metrics.json), [training report](../evidence/discrete/largeworld_training.json) |
| Continuous controller, 100 worlds | [Aggregates](../evidence/continuous/controller_results.json), [episode records](../evidence/continuous/controller_episodes.json), [scenario and model hashes](../evidence/continuous/paper_run_provenance.json) |
| Continuous controller, 90 held-out worlds | [Aggregates](../evidence/continuous/heldout_controller_results.json) |
| GATeD, 100 worlds | [Selection manifest](../evidence/discrete/selection_manifest.json), [episode records and aggregates](../evidence/discrete/controller_results.json) |

Some historical reports are readable exports with the original machine's
absolute paths removed. Their embedded identifiers describe the source records.
The development overlap files retain the scene and proposal hashes and list the
SHA-256 of each original source manifest.

## Controller benchmarks

The full controller suites require the original binary PNG dataset, with
`divided_world_1`, `divided_world_2`, and `divided_world_3` under its root.
The distributions, map identities, and controller outcomes are in the evidence
above. The bundled demos use synthetic worlds.

```bash
export TRUE_WORLD_DATA_ROOT=/path/to/new_true_world_data

python -m scripts.run_continuous_benchmark \
  --checkpoint-contract swept_typed_raw7 \
  --swept-aabb-broad-phase \
  --output-directory outputs/continuous_waypoints \
  --fail-fast

python -m dadence_discrete run --workers 1
```

For a short continuous benchmark run, add `--limit-per-suite 1` and use a new
output directory. For the training-disjoint continuous controller subset, add
`--offset-per-suite 5` and run both suites. Scenario hashes identify the frozen
world geometry and waypoint routes. The continuous manifest hash also includes
the checkpoint path, so its digest can differ after relocation even when the
scenario and checkpoint hashes agree.

A seeded replay on a different PyTorch or hardware build can differ around
floating-point threshold ties. Compare per-episode commits and audit outcomes
before drawing conclusions from a difference.

## Training source

| Stage | Entry point |
| --- | --- |
| Continuous primitives and goal-directed task adaptation | [Continuous training CLI](../continuous_swept_gat/train.py) |
| Continuous deployment-distribution adaptation | [Fine-tuning CLI](../dadence_collision_gat/deployment_swept_finetune/__main__.py) |
| Continuous closed-loop replay and fine-tuning | [Mining and training CLI](../scripts/train_closed_loop_swept.py), [protocol](closed_loop_finetuning.md) |
| Grid primitive pretraining | [Training pipeline](../discrete_dstar_gat_raw5/training.py) |
| Grid 50–100-cell world adaptation | [Training CLI](../discrete_dstar_gat_raw5_largeworld_fix/training.py), [threshold study](../discrete_dstar_gat_raw5_largeworld_fix/recalibration.py) |

Quick checks for the training pipelines write new artifacts under `outputs/`.

```bash
python -m continuous_swept_gat.train --smoke --output outputs/continuous_primitives_smoke

python -m dadence_collision_gat.deployment_swept_finetune \
  --smoke --source-checkpoint checkpoints/continuous_pretrained.pt \
  --output outputs/continuous_deployment_smoke
```

The frozen weights are provided for inference. The full research training
lineage used generated datasets, calibration splits and, for the final
continuous stage, controller proposals mined from development worlds. The
[continuous training evidence](../evidence/continuous/training/) records the
saved configurations, benchmark state, and selected checkpoints.

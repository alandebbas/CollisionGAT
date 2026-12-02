# Checkpoints

The two inference checkpoints are the original files for the configurations
used in the paper. Refer to [reproducibility](../docs/reproducibility.md) for
the benchmark commands.

| Checkpoint | Role | SHA-256 |
| --- | --- | --- |
| `continuous_swept.pt` | Deployed raw-seven swept model | `2c47b9106d1d1c60775999f164f61dbb229ec4eeba39f03bcca2aa36e135298f` |
| `discrete_raw5.pt` | Deployed raw-five grid model | `597a9c687ba04c5a08b8af4260cfa8a0e4ce636ed75afde7ed9c06743d082829` |
| `continuous_pretrained.pt` | Continuous primitive and goal-directed training | See `SHA256SUMS` |
| `continuous_deployment.pt` | Source weights for final continuous closed-loop fine-tuning | See `SHA256SUMS` |
| `discrete_pretrained.pt` | Source weights for large-world grid fine-tuning | See `SHA256SUMS` |

The older endpoint checkpoints support the retained continuous architecture
and runtime tests. Use `continuous_swept.pt` for the paper’s continuous
controller and swept collision decisions.

```bash
cd checkpoints
shasum -a 256 -c SHA256SUMS
```

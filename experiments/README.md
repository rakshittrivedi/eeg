# Config-Driven Experiments

Run reproducible experiments using YAML configuration files in `configs/`:

```bash
python experiments/run_experiment.py --config configs/default_experiment.yaml
python experiments/run_experiment.py --config configs/rl_clinical_reward.yaml
python experiments/run_experiment.py --config configs/smoke_test.yaml
```

Each run writes an isolated directory under `experiments/runs/<name>_<run_id>/` containing:
- `config_snapshot.yaml` — frozen experiment configuration
- `metrics.csv` — step-level training and evaluation scalars
- `tensorboard/` — TensorBoard event logs (`tensorboard --logdir experiments/runs`)
- `checkpoints/` — serialized `.pth` and `.pkl` model checkpoints
- `run.log` — structured execution logs
- `summary.json` — final comparison metrics

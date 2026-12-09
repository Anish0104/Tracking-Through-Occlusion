# Tracking Through Occlusion

Team 15, Brain-Inspired Computing (16:198:525), Fall 2026.
Anuj Bohra, Kunal Pasad, Anish V Shirodkar, Krisha Borana.

Does a recurrent spiking neural network keep track of a moving object while the object is hidden behind a barrier, and does its internal state help it recover when the object reappears? We compare it with a CNN-GRU, a Kalman tracker and a last-position baseline on generated videos with exact labels.

## Who owns what

| Folder | Owner | Task |
|---|---|---|
| `data/` | Krisha | Full video generator, labels, splits |
| `models/` | Anish | Recurrent SNN, training, state-reset ablation, spike counts |
| `baselines/` | Anuj | CNN-GRU, centroid detector + Kalman, last-position |
| `eval/`, `demo/` | Kunal | Metrics, statistics, figures, animation |
| `common/` | Everyone | Shared loss and prediction-file format (change only by agreement) |

The rules that keep these tasks independent are in [CONTRACT.md](CONTRACT.md). The full task description is in `docs/Team15_Task_Division.pdf`.

## Results

Official test bank `generator_test_s300_v1`: 1,000 videos, 40 frames each, hidden durations 0, 2, 4, 8 and 12 frames (12 never appears in training or validation). Errors are disk-center errors in pixels; the SNN rows are mean ± sd over training seeds 0, 1 and 2.

| Model | Overall | Visible | Hidden | Hidden, 12-frame occlusion |
|---|---|---|---|---|
| Recurrent SNN | 2.40 ± 0.13 | 2.51 ± 0.07 | 2.07 ± 0.31 | 2.56 ± 0.30 |
| SNN, state reset at occlusion onset | 5.50 ± 0.24 | 4.36 ± 0.27 | 11.30 ± 0.30 | 11.52 ± 0.74 |
| Kalman (centroid detector) | 0.30 | 0.10 | 0.82 | 1.09 |
| Last observed position | 1.32 | 0.12 | 6.35 | 9.15 |

- The SNN's recurrent state carries the target through occlusion. Resetting it at occlusion onset raises hidden-frame error from 2.07 to 11.30 px (paired difference −9.23 px, 95% CI [−9.54, −8.92]; the intact SNN is better on 99.7% of videos), and 43% of reset videos never re-lock after the disk reappears, against 0.7% for the intact SNN.
- SNN error barely changes with occlusion length (1.83 px at 2 frames, 2.56 px at 12) or motion type (smooth vs constant ratio 1.05; Kalman 2.55).
- The SNN localizes less precisely than the classical tracker on visible frames (2.5 vs 0.1 px), so its overall error is higher than holding the last position, while its hidden-frame error is 4.3 px lower.

Full tables: [`docs/results/report.txt`](docs/results/report.txt) and `docs/results/results.json`. Figures: `docs/figures/`. Animation: `docs/tracking_longest.gif`.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
export PYTHONPATH=$PWD

# data cache (train seed 100, val seed 200; the test bank, seed 300, is never cached)
python -m baselines.data_cache --data generator --cache-dir checkpoints/data_cache

# SNN: train and predict each seed (details in models/README.md)
for s in 0 1 2; do
  python -m models.train_snn --seed $s --data generator --device mps --cache-dir checkpoints/data_cache
  python -m models.predict_snn --seed $s --device mps --verify
done

# baselines: GRU training and prediction are in baselines/HANDOFF.md
python -m baselines.predict --model last_pos --data generator
python -m baselines.predict --model kalman   --data generator

# evaluation
python -m eval.report  --data generator --json docs/results/results.json --out docs/results/report.txt
python -m eval.figures --data generator --out-dir docs/figures
python -m demo.animate --data generator --pick longest
```

Prediction files are kept in `preds/`, so the evaluation steps run without retraining.

## Quick look at the data

```python
from data.starter import make_batch
b = make_batch(n=4, seed=0)
print(b["frames"].shape, b["xy"].shape, b["visible_frac"].shape)
```

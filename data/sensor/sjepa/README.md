# S-JEPA for stroke-rehab sensor skeletons

We reuse public code ideas because official S-JEPA code is not released:

| Source | What we reuse |
|---|---|
| [Meta I-JEPA](https://github.com/facebookresearch/ijepa) | EMA teacher encoder, predictor, latent prediction |
| [MAMP](https://github.com/maoyunyao/MAMP) | Skeleton patch embed, motion-aware masking, T=120 |
| [S-JEPA paper](https://sjepa.github.io/) | Latent targets + centering + activity fine-tuning |

Cloned references live in `sensor_work/third_party/` (gitignored). Trainable code is here under `data/sensor/sjepa/`.

## Data

```bash
PYTHONPATH=. .venv/bin/python -m data.sensor.export_skeleton_seq --jobs 8
# -> sensor_work/skeleton_seq/<trial_id>.npz   joints (T, 12, 3)
```

## Train on Delta

```bash
# after rsync of data/sensor/sjepa and the skeleton_seq folder
sbatch data/sensor/sjepa/delta/train_sjepa.sbatch
```

## Regularization / diagnose (after first joints run)

```bash
# reuses sensor_work/sjepa_runs/pretrain/encoder_last.pt
sbatch data/sensor/sjepa/delta/train_sjepa_reg.sbatch
```

- Linear probe → did pretrain learn useful features?
- Regularized finetune → dropout, weight decay, val early-stop, strong aug  
  (selects `best.pt` by **validation** accuracy, not train)

## Local smoke test

```bash
PYTHONPATH=. .venv/bin/python -m data.sensor.sjepa.train pretrain \
  --data sensor_work/skeleton_seq --out /tmp/sjepa_smoke --epochs 2 --batch-size 8 --workers 0
```

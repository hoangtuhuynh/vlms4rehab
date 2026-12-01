# S-JEPA Code Guide (for code review)

**Purpose:** Help locate our JEPA implementation, understand what each file does, and how to run it.  
**Repo path:** `data/sensor/sjepa/`  
**Student:** Hoang Tu Huynh · VLMs4Rehab · Cal Poly Pomona

Official S-JEPA code is not public. This is a **minimal** implementation using ideas from:

- Meta I-JEPA: https://github.com/facebookresearch/ijepa  
- MAMP: https://github.com/maoyunyao/MAMP  
- S-JEPA paper: https://sjepa.github.io/

---

## 1. Where everything lives

```
data/sensor/
  export_skeleton_seq.py          # Step 0: export trials → sequence .npz
  baseline.py                     # RF baseline (sensor stats); hybrid reuses trial_features()
  sjepa/
    __init__.py
    dataset.py                    # load .npz, T=120, aug, subject val split
    model.py                      # encoder + EMA teacher + predictor + ActivityHead
    train.py                      # pretrain / finetune / eval / diagnose CLI
    hybrid.py                     # JEPA embedding + RF-style sensor stats
    ensemble.py                   # majority vote with VLM preds
    README.md
    CODE_GUIDE.md                 # this file
    delta/
      train_sjepa.sbatch          # joints pretrain→finetune→eval
      train_sjepa_sensors.sbatch  # 76-channel token experiment
      train_sjepa_reg.sbatch      # probe + regularized finetune + hybrid
      SYNC_AND_RUN.md             # rsync / Delta notes
```

**Not in GitHub (gitignored `sensor_work/`):**

- `sensor_work/skeleton_seq/*.npz` — exported sequences  
- `sensor_work/sjepa_runs/` — checkpoints, preds, metrics  
- `sensor_work/trials_25hz/` — preprocessed wearable trials  

---

## 2. What each file does

| File | Job |
|---|---|
| `export_skeleton_seq.py` | Build `joints (T,12,3)` + `sensors (T,76)` per trial |
| `dataset.py` | Dataset loader; resize to T=120; input modes `joints/sensors/both/rich`; subject holdout for val |
| `model.py` | S-JEPA: SkeletonEncoder, Predictor, EMA target encoder, motion-aware masking, ActivityHead |
| `train.py` | CLI: `pretrain`, `finetune` (val/early-stop/dropout), `eval`, `diagnose` |
| `hybrid.py` | Frozen JEPA embeddings + RF-style sensor stats → RF/LogReg (near-RF accuracy; not JEPA-alone) |
| `ensemble.py` | Majority vote of VLM ± S-JEPA/hybrid preds |
| `delta/train_sjepa.sbatch` | First joints run on Delta (~69.3% test) |
| `delta/train_sjepa_sensors.sbatch` | 76-ch experiment (~61%) |
| `delta/train_sjepa_reg.sbatch` | Linear probe + regularized finetune + hybrid |

---

## 3. End-to-end pipeline (JEPA alone)

```
trials_25hz  --export_skeleton_seq.py-->  skeleton_seq/*.npz
                                              |
                                         dataset.py
                                              |
                              train.py pretrain  (model.py)
                                              |
                                    encoder_last.pt
                                              |
                              train.py finetune  (+ ActivityHead)
                                              |
                                       best.pt
                                              |
                                 train.py eval test
                                              |
                              preds_test.csv / metrics_test.json
```

**Observed JEPA-alone test accuracy (joints):** ~69.3% (RF ~89.3%).  
Frozen JEPA embeddings alone ~35–51% → pretrain features are still weak for activity ID.

---

## 4. How to run

### 4.1 Export sequences (once)

```bash
cd /path/to/vlms4rehab
PYTHONPATH=. python -m data.sensor.export_skeleton_seq --jobs 8
# -> sensor_work/skeleton_seq/<trial_id>.npz
```

### 4.2 Local smoke test

```bash
PYTHONPATH=. python -m data.sensor.sjepa.train pretrain \
  --data sensor_work/skeleton_seq \
  --out /tmp/sjepa_smoke \
  --epochs 2 --batch-size 8 --workers 0
```

### 4.3 Full joints train (Delta)

```bash
# sync code + skeleton_seq first (see delta/SYNC_AND_RUN.md)
sbatch data/sensor/sjepa/delta/train_sjepa.sbatch
```

This runs: pretrain 200 epochs → finetune 100 → eval test/none.

### 4.4 Regularized / diagnose follow-up (Delta)

Requires existing `sensor_work/sjepa_runs/pretrain/encoder_last.pt`:

```bash
sbatch data/sensor/sjepa/delta/train_sjepa_reg.sbatch
```

### 4.5 Useful CLI flags (`train.py finetune`)

| Flag | Meaning |
|---|---|
| `--input joints\|sensors\|both\|rich` | what the encoder sees |
| `--linear-probe` | freeze encoder; test pretrain quality |
| `--val-frac 0.15` | subject holdout for validation |
| `--patience 15` | early stop on val |
| `--drop 0.1` | dropout |
| `--weight-decay 0.1` | AdamW weight decay |
| `--strong-augment` | stronger geometric aug |

### 4.6 Eval a checkpoint

```bash
PYTHONPATH=. python -m data.sensor.sjepa.train eval \
  --checkpoint sensor_work/sjepa_runs/finetune/best.pt \
  --split test \
  --out sensor_work/sjepa_runs/finetune
```

---

## 5. Suggested files to inspect first (why JEPA-alone is weak)

If reviewing why accuracy is low, start here:

1. **`model.py`** — masking (`motion_aware_mask`), latent loss (`forward_pretrain`), feature pooling (`forward_features`), `ActivityHead`  
2. **`dataset.py`** — joint normalization / augmentation; only 12 reconstructed joints for `--input joints`  
3. **`train.py`** — pretrain vs finetune loops; older runs selected `best.pt` by train acc (overfit); newer flags add val/early-stop/dropout  
4. **`export_skeleton_seq.py`** — how 3D joints are reconstructed from wearable angles (not Kinect)

**Working hypothesis for low JEPA-alone accuracy:**

- Input is a simplified 12-joint stick figure vs RF’s full tabular sensor stats  
- Pretrain embeddings are only moderately informative (probe ~35–51%)  
- Early finetune overfit train subjects (train≃94% / test≃69%)  

---

## 6. Related but separate

| Piece | Path | Note |
|---|---|---|
| RF baseline | `data/sensor/baseline.py` | ~89.3% test |
| Hybrid (JEPA+sensor stats) | `sjepa/hybrid.py` | ~88%; gain mostly from sensor stats |
| VLM ensemble vote | `sjepa/ensemble.py` | 3-VLM vote ~78.2% |

Hybrid/ensemble are for analysis; **JEPA-alone** core is `model.py` + `train.py` + `dataset.py`.

---

## 7. Environment notes

- Training used NCSA Delta GPU (`bddu-delta-gpu`), conda env `cvfm4rehab`  
- Large data/checkpoints stay in `sensor_work/` (not in git)  
- From repo root, always set `PYTHONPATH=.` when running modules  

---

*Contact: Hoang Tu Huynh — happy to walk through any file on request.*

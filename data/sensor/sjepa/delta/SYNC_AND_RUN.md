# Sync S-JEPA to Delta and run

From your Mac (repo root), after Duo login works:

```bash
# 1) code
rsync -avR \
  data/sensor/export_skeleton_seq.py \
  data/sensor/sjepa \
  hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/

# 2) skeleton sequences (~ exported joints; large)
rsync -av \
  sensor_work/skeleton_seq \
  hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/
```

On Delta:

```bash
cd /u/hhuynh1/vlms4rehab
mkdir -p logs
# if torch/peft already in .venv from LoRA work, reuse it
sbatch data/sensor/sjepa/delta/train_sjepa.sbatch
```

Expected outputs:
- `sensor_work/sjepa_runs/pretrain/encoder_last.pt`
- `sensor_work/sjepa_runs/finetune/best.pt`
- `sensor_work/sjepa_runs/finetune/metrics_test.json`  ← compare to RF 89.3% / VLM 73.9%

## Richer input (76 sensor channels)

Joints-only got 69.3%. Next experiment uses all wearable channels:

```bash
# on Mac: sync updated code
rsync -avR \
  data/sensor/export_skeleton_seq.py \
  data/sensor/sjepa \
  hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/
```

On Delta (needs `sensor_work/trials_25hz` already there to upgrade npz files):

```bash
cd /u/hhuynh1/vlms4rehab
sbatch data/sensor/sjepa/delta/train_sjepa_sensors.sbatch
squeue -u hhuynh1
```

Compare:
- joints: `sensor_work/sjepa_runs/finetune/metrics_test.json` → 69.3%
- sensors: `sensor_work/sjepa_runs/finetune_sensors/metrics_test.json`

## Regularization + pretrain diagnosis (next after professor feedback)

Addresses overfitting (train≃94% / test≃69%) and checks whether pretrain learned useful features.

On Mac, sync code then on Delta:

```bash
rsync -avR data/sensor/sjepa \
  hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/

# on Delta (needs existing pretrain/encoder_last.pt)
cd /u/hhuynh1/vlms4rehab
sbatch data/sensor/sjepa/delta/train_sjepa_reg.sbatch
squeue -u hhuynh1
```

What it runs:
1. **Linear probe** (frozen encoder) → `sensor_work/sjepa_runs/finetune_probe/`  
   If test acc is near chance (~11%), pretrain is weak; if decent, pretrain helps.
2. **Regularized full finetune** → `sensor_work/sjepa_runs/finetune_reg/`  
   dropout 0.1, weight decay 0.1, label smoothing 0.05, strong aug,  
   subject-holdout val (15%), early stop patience 15, select `best.pt` by **val** not train.
3. **High-upside hybrid** → `sensor_work/sjepa_runs/hybrid_jepa_rf/`  
   JEPA motion embeddings **+** the same tabular sensor stats used by Random Forest.  
   This is the accuracy-jump experiment (JEPA-only was 69%; RF-style sensors ~89%).

Pull results:
```bash
rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune_probe/ \
  sensor_work/sjepa_runs/finetune_probe/
rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune_reg/ \
  sensor_work/sjepa_runs/finetune_reg/
```

## Ensemble (VLM + S-JEPA)

On Mac, pull S-JEPA test preds then score:

```bash
mkdir -p sensor_work/sjepa_runs/finetune sensor_work/sjepa_runs/finetune_sensors
rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune/preds_test.csv \
  sensor_work/sjepa_runs/finetune/
rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune_sensors/preds_test.csv \
  sensor_work/sjepa_runs/finetune_sensors/
PYTHONPATH=. .venv/bin/python -m data.sensor.sjepa.ensemble
```

VLM-only majority (plot + plot_text + poses_adaptive) is already **78.2%** on the 326 test trials (best single VLM was plot_text 76.1%).

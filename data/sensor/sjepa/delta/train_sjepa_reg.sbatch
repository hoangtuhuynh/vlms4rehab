#!/bin/bash
#SBATCH --job-name=sjepa-reg
#SBATCH --account=bddu-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/sjepa_reg_%j.out
#SBATCH --error=logs/sjepa_reg_%j.err

# Diagnose pretrained joints encoder + regularized finetune (addresses overfitting).
# Reuses existing pretrain checkpoint; does NOT re-pretrain.
#
# 1) Linear probe  -> is pretrain learning useful movement features?
# 2) Full finetune with dropout / weight decay / strong aug / val early-stop

set -eo pipefail
cd /u/hhuynh1/vlms4rehab
mkdir -p logs sensor_work/sjepa_runs

module load pytorch-conda/2.8
eval "$(conda shell.bash hook)"
conda activate cvfm4rehab
export PYTHONPATH=/u/hhuynh1/vlms4rehab
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

DATA=sensor_work/skeleton_seq
PRE=sensor_work/sjepa_runs/pretrain
PROBE=sensor_work/sjepa_runs/finetune_probe
REG=sensor_work/sjepa_runs/finetune_reg

if [[ ! -f "$PRE/encoder_last.pt" ]]; then
  echo "ERROR: missing $PRE/encoder_last.pt — run train_sjepa.sbatch first (or re-pretrain)."
  exit 1
fi

echo "=== diagnose pretrain loss curve ==="
python -m data.sensor.sjepa.train diagnose --pretrain-dir "$PRE" --out "$PRE"

echo "=== linear probe (freeze encoder) ==="
python -m data.sensor.sjepa.train finetune \
  --data "$DATA" --input joints \
  --checkpoint "$PRE/encoder_last.pt" \
  --out "$PROBE" \
  --linear-probe \
  --epochs 50 --batch-size 32 --lr 1e-3 \
  --drop 0.0 --weight-decay 0.05 \
  --val-frac 0.15 --patience 10 \
  --workers 4

python -m data.sensor.sjepa.train eval \
  --data "$DATA" --input joints \
  --checkpoint "$PROBE/best.pt" --split test --out "$PROBE"

echo "=== regularized full finetune ==="
python -m data.sensor.sjepa.train finetune \
  --data "$DATA" --input joints \
  --checkpoint "$PRE/encoder_last.pt" \
  --out "$REG" \
  --epochs 100 --batch-size 32 --lr 3e-4 \
  --drop 0.1 --weight-decay 0.1 \
  --label-smoothing 0.05 \
  --val-frac 0.15 --patience 15 \
  --strong-augment \
  --workers 4

python -m data.sensor.sjepa.train eval \
  --data "$DATA" --input joints \
  --checkpoint "$REG/best.pt" --split test --out "$REG"

echo "=== diagnose report ==="
python -m data.sensor.sjepa.train diagnose \
  --pretrain-dir "$PRE" \
  --checkpoint "$REG/best.pt" \
  --out "$REG"

echo "=== HIGH-UPSIDE hybrid: JEPA embeddings + RF sensor stats ==="
HYB=sensor_work/sjepa_runs/hybrid_jepa_rf
python -m data.sensor.sjepa.hybrid \
  --seq "$DATA" \
  --trials sensor_work/trials_25hz \
  --jepa-checkpoint "$PRE/encoder_last.pt" \
  --out "$HYB" \
  --batch-size 32 --workers 4 --head both

echo done
echo "Compare:"
echo "  baseline joints:      sensor_work/sjepa_runs/finetune/metrics_test.json      (~69.3%)"
echo "  linear probe:         $PROBE/metrics_test.json"
echo "  regularized finetune: $REG/metrics_test.json"
echo "  hybrid JEPA+sensors:  $HYB/summary.json   <-- expected big jump toward RF"

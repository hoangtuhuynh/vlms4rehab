#!/bin/bash
#SBATCH --job-name=sjepa-rehab
#SBATCH --account=bddu-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sjepa_%j.out
#SBATCH --error=logs/sjepa_%j.err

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
FT=sensor_work/sjepa_runs/finetune

echo "=== pretrain ==="
python -m data.sensor.sjepa.train pretrain \
  --data "$DATA" --out "$PRE" \
  --epochs 200 --batch-size 32 --lr 1e-3 --workers 4

echo "=== finetune ==="
python -m data.sensor.sjepa.train finetune \
  --data "$DATA" --out "$FT" \
  --checkpoint "$PRE/encoder_last.pt" \
  --epochs 100 --batch-size 32 --lr 3e-4 --workers 4

echo "=== eval test ==="
python -m data.sensor.sjepa.train eval \
  --data "$DATA" --checkpoint "$FT/best.pt" --split test --out "$FT"

echo "=== eval none ==="
python -m data.sensor.sjepa.train eval \
  --data "$DATA" --checkpoint "$FT/best.pt" --split none --out "$FT"

echo done

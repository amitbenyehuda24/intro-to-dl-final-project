#!/bin/bash
# Baseline runs on the cluster:   sbatch scripts/run_baseline.sbatch
# Assumes a Slurm cluster. Set the environment name and the partition / GPU type
# your cluster asks for. Run from the project root.
#SBATCH --job-name=campus-knn
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=campus-knn-%j.out

set -euo pipefail
PHOTOS=${PHOTOS:-data/campus_photos}
LABELS=${LABELS:-data/labels.csv}

# module load anaconda && source activate campus     # <- adapt to your cluster

nvidia-smi
for backbone in dinov2_b dinov2_s resnet50 convnext_t; do
  python src/baseline_knn.py --labels "$LABELS" --photos "$PHOTOS" \
    --backbone "$backbone" --workers 6 --ablations
done
cat runs/results.csv

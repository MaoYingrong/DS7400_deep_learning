#!/bin/bash
# Train Levels 0-2 x 3 seeds on CPU (L1/L2 about 30 s per run, L0 about 3.5 min per run on 8 cores).
# Submit from the repo root:  HW4_WORKDIR=/path/to/workdir sbatch training/hw4/slurm/train.sbatch
#SBATCH --job-name=hw4_train
#SBATCH --account=ds7200-apt4c
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=hw4_train_%j.out
set -euo pipefail
PY=${PY:-python}
"$PY" training/hw4/train.py --threads 8 "$@"

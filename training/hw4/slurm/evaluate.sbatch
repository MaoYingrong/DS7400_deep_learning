#!/bin/bash
# Evaluations 1-3 on the test set (about 5 minutes on 8 cores).
# Submit from the repo root:  HW4_WORKDIR=/path/to/workdir sbatch training/hw4/slurm/evaluate.sbatch
#SBATCH --job-name=hw4_eval
#SBATCH --account=ds7200-apt4c
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=hw4_eval_%j.out
set -euo pipefail
export OMP_NUM_THREADS=8
PY=${PY:-python}
"$PY" training/hw4/evaluate.py "$@"

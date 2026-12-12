#!/bin/bash
# SPECTER2 encoding on one GPU (about 1 minute on an RTX 3090). Adjust --account/--partition to your allocation.
# Submit from the repo root:  HW4_WORKDIR=/path/to/workdir sbatch training/hw4/slurm/encode_specter2.sbatch
#SBATCH --job-name=hw4_encode
#SBATCH --account=ds7200-apt4c
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=hw4_encode_%j.out
set -euo pipefail
PY=${SPECTER2_PY:-python}        # an environment with `adapters` (see training/hw4/requirements-encode.txt)
"$PY" training/hw4/encode_specter2.py "$@"

#!/bin/sh
# Slurm job for one command. Submit it from the root of the project on the cluster:
# sbatch gpu/job.sh hit_finding find local/runs/piano-60 --fps 60
# Training on pads at 240 fps needs more memory than a T4 has, so it asks for an A40.
# Without --propagate=NONE, a job gets the login machine's limit of 100 threads for each user,
# and two jobs on one machine use more.
#SBATCH --job-name=fyp
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --propagate=NONE
#SBATCH --output=local/runs/job-%j.log
set -eu
umask 077
export UV_CACHE_DIR="$PWD/local/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/local/python"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
local/bin/uv sync --project gpu --locked
echo "$@"  # So that the log shows the settings.
gpu/.venv/bin/python -m "$@"

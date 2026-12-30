#!/bin/sh
# Slurm job for gpu/track_on_cluster.sh. Submit it from the root of the project on the cluster.
#SBATCH --job-name=hand-tracking
#SBATCH --dependency=singleton
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=local/runs/cluster.log
set -eu
umask 077
export UV_CACHE_DIR="$PWD/local/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/local/python"
export PYTHONUNBUFFERED=1  # Show progress in the log while the job runs.
hostname
nvidia-smi --query-gpu=name --format=csv,noheader
local/bin/uv sync --project gpu --locked

for file in "$@"; do
    run="local/runs/${file%.*}"
    # After a dropped connection, keep finished runs that match the uploaded clip.
    if [ -e "$run/source.sha256" ]; then
        digest=$(sha256sum "local/inputs/$file")
        if grep -q "^${digest%% *} " "$run/source.sha256"; then
            continue
        fi
        rm -r "$run"
    fi
    gpu/.venv/bin/python -m hand_tracking track "local/inputs/$file" "$run"
done

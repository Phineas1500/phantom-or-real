#!/bin/bash
#SBATCH -A scholar
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --constraint=J
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:55:00
#SBATCH --job-name=nx
#SBATCH --output=slurm_logs/nx_%j.out
#SBATCH --error=slurm_logs/nx_%j.err
# One stage of scripts/nx_neuron_job.py on Scholar (or, with
# NX_ENTRY=nx_leg_job.py and NX4_MODE, one pass of the legibility job): a 27B
# model in bf16 across the two A40s of one J node. The build context is assembled before submission,
# so the job runs the registered files and not whatever the working tree holds
# when it starts. Every NX* variable in the submitting environment reaches the
# job (model, write layer, pins, arms, seeds):
#   scripts/nx_context.sh results/loop_screen/nx nxr_ctx
#   NX_STAGE=route NX_WX_JOB=A NX_K_ARM=8 NX_CTX=results/loop_screen/nx/nxr_ctx \
#     NX_OUT=results/loop_screen/nx/ka sbatch --export=ALL scripts/nx_scholar.sbatch
set -euo pipefail
cd /scratch/scholar/$USER/phantom-or-real
ENTRY=${NX_ENTRY:-nx_job.py}
: "${NX_CTX:?context directory from scripts/nx_context.sh}" "${NX_OUT:?output directory}"
if [ "$ENTRY" = nx_job.py ]; then : "${NX_STAGE:?source, read or route}" "${NX_WX_JOB:?A or B}"; fi
mkdir -p slurm_logs "$NX_OUT"
module load conda/2024.09
conda activate /scratch/scholar/$USER/conda-envs/phantom
export HF_HOME=/scratch/scholar/$USER/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TMPDIR=/scratch/scholar/$USER/tmp
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Node: $(hostname)"; echo "Started: $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
sha256sum "$NX_CTX/$ENTRY"
env | grep '^NX' | sort

NX_APP_DIR=$NX_CTX GMN_OUTPUT_DIR=$NX_OUT python -u "$NX_CTX/$ENTRY"

echo "Finished: $(date)"

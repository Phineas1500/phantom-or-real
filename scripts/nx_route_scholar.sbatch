#!/bin/bash
#SBATCH -A scholar
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --constraint=J
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=02:30:00
#SBATCH --job-name=nx_route
#SBATCH --output=slurm_logs/nx_route_%j.out
#SBATCH --error=slurm_logs/nx_route_%j.err
# Rider NX-r on Scholar: Gemma-3-27B bf16 across the two A40s of one J node.
# The build context is assembled before submission, so the job runs the
# registered files and not whatever the working tree holds when it starts:
#   scripts/nx_context.sh results/loop_screen/nx nxr_ctx
#   sbatch --export=ALL,NX_WX_JOB=A,NX_CTX=results/loop_screen/nx/nxr_ctx scripts/nx_route_scholar.sbatch
set -euo pipefail
cd /scratch/scholar/$USER/phantom-or-real
JOB=${NX_WX_JOB:?A or B}
CTX=${NX_CTX:?context directory from scripts/nx_context.sh}
OUT=results/loop_screen/nx/k$(echo "$JOB" | tr 'AB' 'ab')
mkdir -p slurm_logs "$OUT"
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
sha256sum "$CTX/nx_job.py" "$CTX/wikihop_wx_pinned.json"

NX_STAGE=route NX_K_ARM=8 NX_WX_JOB=$JOB NX_APP_DIR=$CTX GMN_OUTPUT_DIR=$OUT python -u "$CTX/nx_job.py"

echo "Finished: $(date)"

#!/bin/bash
#SBATCH -A scholar
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --constraint=J
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --time=02:50:00
#SBATCH --job-name=leace_erasure
#SBATCH --output=slurm_logs/leace_erasure_%j.out
#SBATCH --error=slurm_logs/leace_erasure_%j.err
# Item DL: one row shard of the complete-erasure run. The code is read from
# DL_CTX, a snapshot of scripts/ and src/ at the registration commit
# (git archive <commit> scripts src | tar -x -C <ctx>), so a shard that starts
# hours later runs the registered files; data paths resolve against the repo.
#   DL_CTX=results/stage2/erasure/dl_ctx DL_ROW_SHARD=0/10 sbatch --export=ALL scripts/stage2_leace_erasure_27b_property.sbatch

set -euo pipefail
: "${DL_CTX:?snapshot dir}" "${DL_ROW_SHARD:?i/n}"

cd /scratch/scholar/$USER/phantom-or-real
mkdir -p slurm_logs results/stage2/erasure docs

module load conda/2024.09
conda activate /scratch/scholar/$USER/conda-envs/phantom

export HF_HOME=/scratch/scholar/$USER/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TMPDIR=/scratch/scholar/$USER/tmp
export BD_PATH=/scratch/scholar/$USER/beyond-deduction
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
mkdir -p "$TMPDIR"

echo "Node: $(hostname)"
echo "Started: $(date)"
echo "ctx: $DL_CTX ($(cat "$DL_CTX/COMMIT" 2>/dev/null))"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

SHARD_TAG="${DL_ROW_SHARD/\//of}"
SUFFIX="${DL_SUFFIX:-leace_erasure_27b_property_shard${SHARD_TAG}}"
ROW_INDICES_ARGS=()
if [ -n "${DL_ROW_INDICES:-}" ]; then
    ROW_INDICES_ARGS=(--row-indices "$DL_ROW_INDICES")
fi

python -u "$DL_CTX/scripts/stage2_subspace_erasure.py" \
    --jsonl results/full/with_errortype/gemma3_27b_infer_property.jsonl \
    --model google/gemma-3-27b-it \
    --model-key gemma3_27b \
    --task infer_property \
    --layers 15,30,40,45,53 \
    --splits results/stage2/splits.jsonl \
    --split-family s1 \
    --heights 3,4 \
    --per-height-label "${DL_PER_HEIGHT_LABEL:-32}" \
    --samples-per-row 1 \
    --conditions "${DL_CONDITIONS:-baseline,erase_within,erase_control_within_shuffle,erase_control_within_randwrite,erase_within_tail,erase_control_within_shuffle_tail,erase_cellmeans_tail,erase_control_toppc7_tail}" \
    --eraser-npz "${DL_ERASER_NPZ:-results/stage2/erasure/leace_erasers_27b_property.npz}" \
    --max-new-tokens 96 \
    --temperature 0.0 \
    --row-shard "$DL_ROW_SHARD" \
    "${ROW_INDICES_ARGS[@]}" \
    --n-devices 2 \
    --n-ctx 4096 \
    --dtype bfloat16 \
    --load-mode no-processing \
    --out-jsonl "results/stage2/erasure/${SUFFIX}.jsonl" \
    --direction-output "results/stage2/erasure/${SUFFIX}_directions.npz" \
    --output "docs/${SUFFIX}.json"

echo "Finished: $(date)"

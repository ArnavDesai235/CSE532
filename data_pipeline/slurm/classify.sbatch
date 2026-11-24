#!/bin/bash
#SBATCH -J wdc-classify
#SBATCH -p defq
#SBATCH --gres=gpu:1
#SBATCH -c 8 --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%A_%a.out
# Step 2b, sharded (GPU job array, one shard per task): classify this task's slice of the products into the
# frozen taxonomy and save category_cache.shard<i>.json. pipeline.sbatch then merges the shards.
# Submit via submit.sh (full | classify). Checkpoints every 500 labels: if a task hits the time limit,
# `bash submit.sh classify` resumes the unfinished shards.
set -eo pipefail
HERE=${SLURM_SUBMIT_DIR:?submit from data_pipeline/ via submit.sh}
source "$HERE/config.sh"
activate_env
cd "$WDC_DIR"
[ -f taxonomy.json ] || { echo "taxonomy.json missing"; exit 1; }
[ -f products.parquet ] || { echo "products.parquet missing: run the parse step first"; exit 1; }
mkdir -p logs
start_ollama
require_model "$LLM_MODEL"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true
# N_SHARDS must be the TOTAL shard count even when only some tasks are resubmitted (e.g. --array=2),
# where SLURM_ARRAY_TASK_COUNT would be 1; submit.sh exports it.
SHARD_ID=$SLURM_ARRAY_TASK_ID N_SHARDS=${N_SHARDS:-$SLURM_ARRAY_TASK_COUNT} \
  python "$HERE/02_categories.py" products.parquet products_cat.parquet

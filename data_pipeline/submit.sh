#!/bin/bash
# Submits the SLURM jobs from the right directory.
#   bash submit.sh            -> parse (CPU) then taxonomy proposal (GPU), chained
#   bash submit.sh pipeline   -> classification + embedding (GPU), after you reviewed taxonomy.json
#   bash submit.sh full       -> parse, then classification sharded over N_SHARDS GPUs (default 5), then embed
#   bash submit.sh classify   -> just the sharded classification (resume after a time-out)
set -eo pipefail
cd "$(dirname "$0")"
source config.sh
mkdir -p logs

case "${1:-first}" in
  first)
    p=$(sbatch --parsable slurm/parse.sbatch)
    t=$(sbatch --parsable --dependency=afterok:$p slurm/propose.sbatch)
    echo "submitted parse=$p, taxonomy=$t (runs after parse succeeds)"
    echo "watch: squeue -u $USER ; tail -f logs/wdc-*_{$p,$t}.out"
    echo "when done: review $WDC_DIR/taxonomy.json, then: bash submit.sh pipeline" ;;
  pipeline)
    [ -f "$WDC_DIR/taxonomy.json" ] || { echo "no taxonomy.json yet"; exit 1; }
    j=$(sbatch --parsable slurm/pipeline.sbatch)
    echo "submitted pipeline=$j ; tail -f logs/wdc-pipeline_$j.out" ;;
  classify)   # sharded LLM classification only (resume after a time-out); N_SHARDS GPUs, default 5.
              # one shard only: N_SHARDS=5 sbatch --array=2 -x orion slurm/classify.sbatch
    [ -f "$WDC_DIR/taxonomy.json" ] || { echo "no taxonomy.json yet"; exit 1; }
    N=${N_SHARDS:-5}; export N_SHARDS=$N
    c=$(sbatch --parsable --array=0-$((N-1)) slurm/classify.sbatch)
    echo "submitted classify array=$c ($N shards); then: bash submit.sh pipeline" ;;
  full)       # parse -> sharded classify -> merge + embed, chained. Needs a reviewed taxonomy.json.
    [ -f "$WDC_DIR/taxonomy.json" ] || { echo "no taxonomy.json yet: copy a reviewed one to $WDC_DIR/"; exit 1; }
    N=${N_SHARDS:-5}; export N_SHARDS=$N
    p=$(sbatch --parsable slurm/parse.sbatch)
    c=$(sbatch --parsable --dependency=afterok:$p --array=0-$((N-1)) slurm/classify.sbatch)
    j=$(sbatch --parsable --dependency=afterok:$c slurm/pipeline.sbatch)
    echo "submitted parse=$p classify=$c ($N shards) pipeline=$j"
    echo "watch: squeue -u $USER ; tail -f logs/wdc-*_{$p,$j}.out logs/wdc-classify_${c}_0.out" ;;
  *) echo "usage: bash submit.sh [pipeline|classify|full]"; exit 1 ;;
esac

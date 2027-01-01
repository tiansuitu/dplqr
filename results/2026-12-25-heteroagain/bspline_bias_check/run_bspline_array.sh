#!/bin/bash
#SBATCH -J bspline_bias
#SBATCH -p stat
#SBATCH -N 1 -c 1
#SBATCH --array=0-99
#SBATCH -o bspline_bias_%A_%a.out

hostname
module load python/3.9
export LD_LIBRARY_PATH=$HOME/R/lib:$LD_LIBRARY_PATH

if [ "$SLURM_ARRAY_TASK_ID" -lt 50 ]; then
  n=1000
  rep=$SLURM_ARRAY_TASK_ID
else
  n=2000
  rep=$((SLURM_ARRAY_TASK_ID - 50))
fi

python3 -B run_bspline.py --sample-sizes "$n" --replication-indices "$rep"

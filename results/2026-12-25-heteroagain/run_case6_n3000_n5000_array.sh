#!/bin/bash
#SBATCH -J case6_big
#SBATCH -p stat
#SBATCH -N 1 -c 1
#SBATCH --array=0-99
#SBATCH -o case6_big_%A_%a.out

hostname
module load python/3.9
export LD_LIBRARY_PATH=$HOME/R/lib:$LD_LIBRARY_PATH

if [ "$SLURM_ARRAY_TASK_ID" -lt 50 ]; then
  n=3000
  rep=$SLURM_ARRAY_TASK_ID
else
  n=5000
  rep=$((SLURM_ARRAY_TASK_ID - 50))
fi

python3 -B run_simulation_n3000_n5000.py --grid full --device cpu --workers 1 \
  --sample-sizes "$n" --replication-indices "$rep" \
  --output-dir "outputs_n${n}_rep$(printf '%03d' "$rep")"

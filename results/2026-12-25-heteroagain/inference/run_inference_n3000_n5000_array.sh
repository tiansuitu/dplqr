#!/bin/bash
#SBATCH -J case6_inf_big
#SBATCH -p stat
#SBATCH -N 1 -c 1
#SBATCH --array=0-99
#SBATCH -o case6_inf_big_%A_%a.out

hostname
module load python/3.9
module load R/4.1
module load readline/7.0
export LD_LIBRARY_PATH=$HOME/R/lib:$LD_LIBRARY_PATH

if [ "$SLURM_ARRAY_TASK_ID" -lt 50 ]; then
  n=3000
  rep=$SLURM_ARRAY_TASK_ID
else
  n=5000
  rep=$((SLURM_ARRAY_TASK_ID - 50))
fi

python3 -B estimate_cov_n3000_n5000.py \
  --sample-sizes "$n" \
  --replication-indices "$rep" \
  --density-backend both

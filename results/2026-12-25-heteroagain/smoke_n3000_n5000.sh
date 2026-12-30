#!/bin/bash
#SBATCH -J case6_big_smoke
#SBATCH -p stat
#SBATCH -N 1 -c 1
#SBATCH -o case6_big_smoke_%j.out

hostname
module load python/3.9
export LD_LIBRARY_PATH=$HOME/R/lib:$LD_LIBRARY_PATH

python3 -B run_simulation_n3000_n5000.py --grid reduced --device cpu --workers 1 \
  --sample-sizes 3000 --replication-indices 0 \
  --output-dir smoke_n3000_reduced

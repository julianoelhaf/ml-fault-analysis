#!/usr/bin/env bash
#SBATCH --job-name=ml-fault
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=ml-fault-%A_%a.log
set -euo pipefail

# Use a prepared shared WORK directory and an activated Python environment.
: "${SLURM_ARRAY_TASK_ID:?Expected an array task}"
: "${SLURM_CPUS_PER_TASK:?Set CPU count}"
for option in "$@"; do
    case "$option" in
        --fold|--fold=*|--jobs|--jobs=*) echo "Slurm sets fold and jobs" >&2; exit 2 ;;
    esac
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -m ml_fault_analysis.train run "$@" \
    --fold "$SLURM_ARRAY_TASK_ID" --jobs "$SLURM_CPUS_PER_TASK"

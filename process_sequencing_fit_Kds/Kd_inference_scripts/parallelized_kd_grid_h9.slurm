#!/bin/bash
#SBATCH -J rerun_kd_inference            # Job name
#SBATCH -n 1                             # Cores per task
#SBATCH -N 1
#SBATCH -t 0-08:30                       # Runtime (D-HH:MM)
#SBATCH -p sapphire,shared
#SBATCH --mem=25600
#SBATCH --array=0-1                      # 4 parallel tasks (pi, sigma, kappa, lambda)
#SBATCH -o outdir/%A_%a.out              # STDOUT (A=array job ID, a=task ID)
#SBATCH -e errdir/%A_%a.err              # STDERR

# --- Setup --------------------------------------------------------------------
set -euo pipefail

# Change to working directory
cd /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/redo_Kd_inference/redo_KD_with_gridstart

# Define directories
outdir='/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/kd_inference/Kd_inference_gridstart'
h9_dir='/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/processed_reads/H9_Omicron_output'

# Replicates list (indexed by SLURM_ARRAY_TASK_ID)
REPLICATES=(mu nu)
replicate="${REPLICATES[$SLURM_ARRAY_TASK_ID]}"

# Create log/output dirs if needed
mkdir -p outdir errdir "$outdir/$replicate"

# --- Env ----------------------------------------------------------------------
module load python/3.12.8-fasrc01
mamba activate /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/chimera_envs/rerun_Kd_inference_env
module unload python/3.12.8-fasrc01 || true

echo "Loaded environment ok"
echo "Replicate: $replicate"
echo "Sample info file: $h9_dir/metadata/sample_info.tsv"
echo "Fluor file: $h9_dir/fluorescence.tsv"
echo "Count  file: $h9_dir/count_table.tsv"

# --- Run ----------------------------------------------------------------------
srun python3 rerun_Kd_inference.py \
  -samp_info    "$h9_dir/metadata/sample_info.tsv" \
  -count_table  "$h9_dir/count_table.tsv" \
  -fluor_data   "$h9_dir/fluorescence.tsv" \
  -replicate    "$replicate" \
  -out_dir      "$outdir/$replicate"

#!/bin/bash
#SBATCH -J full_model_lm_%j
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -t 0-08:30
#SBATCH -p sapphire,shared
#SBATCH --mem=64G
#SBATCH -o linear_model_error_files_all/%j.out
#SBATCH -e linear_model_error_files_all/%j.err
#SBATCH --array=0-4

cd /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun

module load python/3.12.8-fasrc01 
mamba activate /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/chimera_envs/rerun_Kd_inference_env
module unload python/3.12.8-fasrc01  # FASRC is weird and needs this called
echo 'Loaded enviornment ok'
echo "Running python script"

INPUT_CSV="tobit_input_chimera.tsv"
REG_TYPE="l1"
KD_COL="inferred_Kd"
CENS_COL="low_Kd"
ANT_COL="antigen_CDR3"

antigens=("H1_CR9114" "H1_CR6261" "H9_CR9114" "H9_CR6261" "H3_CR9114")
kd_cutoff=(7 7 7 7 6.5)
lambdas=(0.001 0.001 0.00075 0.00075 0.000875)
orders=(5 5 5 5 4)

#H1_CR9114: 0.001
#H1_CR6261: 0.001
#H9_CR9114: 0.00075
#H9_CR6261: 0.00075
#H3_CR9114: 0.000875


run_idx=SLURM_ARRAY_TASK_ID
antigen_val=${antigens[$run_idx]}
kd_cut_val=${kd_cutoff[$run_idx]}
pen_val=${lambdas[$run_idx]}
order_val=${orders[$run_idx]}

FIT_SEED=$((run_idx+102826))
CHECK_REDUN=0

OUTPREFIX="${antigen_val}_p${pen_val}_o${order_val}_full_model"
OUTDIR="/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun/training_gridsearch_csvs/final_models"

echo "Antigen: ${antigen_val} | Lambda: ${pen_val} | Order: ${order_val} | Kd cut: ${kd_cut_val}"


python3 tobit_model_infer_Kd.py \
    --csv_loc "${INPUT_CSV}" \
    --antigen "${antigen_val}" \
    --antigen_column "${ANT_COL}" \
    --order "${order_val}" \
    --num_folds "-1" \
    --fold_idx "-1" \
    --penalization "${pen_val}" \
    --reg_type "${REG_TYPE}" \
    --output_save_loc "${OUTDIR}" \
    --output_file_prefix "${OUTPREFIX}" \
    --seed "${FIT_SEED}" \
    --left_censor "${kd_cut_val}" \
    --kd_column_name "${KD_COL}" \
    --censor_column_name "${CENS_COL}" \
    --check_redundancy "${CHECK_REDUN}" \
    > "linear_model_error_files_all/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_progress.out"

echo "Done. Shutting down."
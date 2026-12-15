#!/bin/bash
#SBATCH -J lm_h3_FINAL_%j
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -t 0-08:30
#SBATCH -p sapphire,shared
#SBATCH --mem=64G
#SBATCH -o linear_model_error_files_all/%j.out
#SBATCH -e linear_model_error_files_all/%j.err
#SBATCH --array=0-419

cd /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun

module load python/3.12.8-fasrc01 
mamba activate /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/chimera_envs/rerun_Kd_inference_env
module unload python/3.12.8-fasrc01  # FASRC is weird and needs this called
echo 'Loaded enviornment ok'

echo "Loaded environment ok"
echo "Running python script"

OUTDIR="/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun/training_gridsearch_csvs/H3_CR9114_correct_lower_bound"
INPUT_CSV="tobit_input_chimera.tsv"
ANTIGEN="H3_CR9114"
NUM_FOLDS=5
REG_TYPE="l1"
CENSOR_L=6.5
KD_COL="inferred_Kd"
CENS_COL="low_Kd"
ANT_COL="antigen_CDR3"

penalization=(0.000001 0.00001 0.0001 0.0005 0.00075 0.001 0.0025 0.005 .01 .1 1 0.00025 0.000875 0.00175)
orders=(1 2 3 4 5 6)
folds=(0 1 2 3 4)

P_SIZE=${#penalization[@]}
O_SIZE=${#orders[@]}
F_SIZE=${#folds[@]}

p_index=$((SLURM_ARRAY_TASK_ID % P_SIZE))
o_index=$(((SLURM_ARRAY_TASK_ID / P_SIZE) % O_SIZE))
f_index=$(((SLURM_ARRAY_TASK_ID / (P_SIZE * O_SIZE)) % F_SIZE))

pen_val=${penalization[$p_index]}
order_val=${orders[$o_index]}
fold_val=${folds[$f_index]}

FIT_SEED=$((p_index * 10000 + o_index * 100 + 1))
CHECK_REDUN=0

OUTPREFIX="H3_CR9114_p${pen_val}_o${order_val}_f${fold_val}"

python3 tobit_model_infer_Kd.py \
    --csv_loc "${INPUT_CSV}" \
    --antigen "${ANTIGEN}" \
    --antigen_column "${ANT_COL}" \
    --order "${order_val}" \
    --num_folds "${NUM_FOLDS}" \
    --fold_idx "${fold_val}" \
    --penalization "${pen_val}" \
    --reg_type "${REG_TYPE}" \
    --output_save_loc "${OUTDIR}" \
    --output_file_prefix "${OUTPREFIX}" \
    --seed "${FIT_SEED}" \
    --left_censor "${CENSOR_L}" \
    --kd_column_name "${KD_COL}" \
    --censor_column_name "${CENS_COL}" \
    --check_redundancy "${CHECK_REDUN}" \
    > "linear_model_error_files_all/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_progress.out"

echo "Done. Shutting down."
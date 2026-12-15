#!/bin/bash
#SBATCH -J tune_lm_%j
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -t 0-08:30
#SBATCH -p sapphire,shared
#SBATCH --mem=64G
#SBATCH -o linear_model_error_files_all/%j.out
#SBATCH -e linear_model_error_files_all/%j.err
#SBATCH --array=0-449

cd /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun

module load python/3.12.8-fasrc01 
mamba activate /n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/chimera_envs/rerun_Kd_inference_env
module unload python/3.12.8-fasrc01  # FASRC is weird and needs this called
echo 'Loaded enviornment ok'
echo "Running python script"

INPUT_CSV="tobit_input_chimera.tsv"
NUM_FOLDS=5
REG_TYPE="l1"
CENSOR_L=7
KD_COL="inferred_Kd"
CENS_COL="low_Kd"
ANT_COL="antigen_CDR3"

antigens=("H1_CR9114" "H1_CR6261" "H9_CR9114" "H9_CR6261" "H3_CR9114")
penalization=(0.00025 0.000875 0.00175)

#penalization=(0.000001 0.00001 0.0001 0.0005 0.00075 0.001 0.0025 0.005 0.01 0.1 1)
#H1_CR9114: 0.001
#H1_CR6261: 0.001
#H9_CR9114: 0.00075
#H9_CR6261: 0.00075
#H3_CR9114: 0.0005

orders=(1 2 3 4 5 6)
folds=(0 1 2 3 4)

A_SIZE=${#antigens[@]}
P_SIZE=${#penalization[@]}
O_SIZE=${#orders[@]}
F_SIZE=${#folds[@]}

# Decode task ID — outermost dimension is antigen
f_index=$((SLURM_ARRAY_TASK_ID % F_SIZE))
o_index=$(((SLURM_ARRAY_TASK_ID / F_SIZE) % O_SIZE))
p_index=$(((SLURM_ARRAY_TASK_ID / (F_SIZE * O_SIZE)) % P_SIZE))
a_index=$(((SLURM_ARRAY_TASK_ID / (F_SIZE * O_SIZE * P_SIZE)) % A_SIZE))

antigen_val=${antigens[$a_index]}
pen_val=${penalization[$p_index]}
order_val=${orders[$o_index]}
fold_val=${folds[$f_index]}

FIT_SEED=$((p_index * 10000 + o_index * 100 + a_index*10 + 1 ))
CHECK_REDUN=0

OUTPREFIX="${antigen_val}_p${pen_val}_o${order_val}_f${fold_val}"
BASE_OUTDIR="/n/holystore01/LABS/desai_lab/Lab/aporet/CHIMERA/linear_model_github_rerun/training_gridsearch_csvs"
OUTDIR="${BASE_OUTDIR}/${antigen_val}"

echo "Antigen: ${antigen_val} | Lambda: ${pen_val} | Order: ${order_val} | Fold: ${fold_val}"


python3 tobit_model_infer_Kd.py \
    --csv_loc "${INPUT_CSV}" \
    --antigen "${antigen_val}" \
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
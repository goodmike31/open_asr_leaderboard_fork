#!/bin/bash
# Evaluate ASR models on Polish BIGOS v2 dataset
# Compatible with Open ASR Leaderboard format

export PYTHONPATH="..":$PYTHONPATH

# Models to evaluate (same as Open ASR Leaderboard)
MODEL_IDs=(
    "openai/whisper-large-v3"
    "openai/whisper-large-v3-turbo"
    "openai/whisper-large-v2"
    "distil-whisper/distil-large-v3"
)

BATCH_SIZE=16
SPLIT="validation"  # Use "test" for final results
CONFIG="all"  # Full BIGOS v2 dataset

num_models=${#MODEL_IDs[@]}

echo "========================================"
echo "Polish ASR Evaluation (BIGOS v2)"
echo "========================================"
echo "Models: ${num_models}"
echo "Split: ${SPLIT}"
echo "Config: ${CONFIG}"
echo ""

for (( i=0; i<${num_models}; i++ ));
do
    MODEL_ID=${MODEL_IDs[$i]}

    echo "----------------------------------------"
    echo "Evaluating: ${MODEL_ID}"
    echo "----------------------------------------"

    python run_eval_polish.py \
        --model_id="${MODEL_ID}" \
        --config="${CONFIG}" \
        --split="${SPLIT}" \
        --batch_size=${BATCH_SIZE} \
        --max_eval_samples=-1

    echo ""
done

echo "========================================"
echo "Evaluation Complete"
echo "========================================"

# Score results
RUNDIR=$(pwd)
cd ../normalizer
python -c "import eval_utils; eval_utils.score_results('${RUNDIR}/results', 'polish')"
cd "${RUNDIR}"

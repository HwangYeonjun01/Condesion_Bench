#!/bin/bash
set -e

# Default values
MODE="sampling"
BATCH_SIZE=1
TEST_DATA_PATH="./data/"
MODEL_LIST=("openai/gpt-oss-120b" "gpt-5-mini" "google/gemini-2.0-flash-lite-001" "anthropic/claude-3.5-sonnet" "meta-llama/llama-3.1-8b-instruct")
VERSION="v1"
SAMPLE_LIST=(2 4 8 16)

START_INDEX=0
END_INDEX=251


for SAMPLE_NUM in "${SAMPLE_LIST[@]}"; do
    echo "==============================="
    echo "[START] SAMPLE NUM: $SAMPLE_NUM"
    echo "==============================="
    for MODEL_NAME in "${MODEL_LIST[@]}"; do
        echo "==============================="
        echo "[START] MODEL: $MODEL_NAME"
        echo "==============================="

        python -m src.main \
            --mode $MODE \
            --version $VERSION \
            --batch_size $BATCH_SIZE \
            --start_index $START_INDEX \
            --end_index $END_INDEX \
            --test_data_path $TEST_DATA_PATH \
            --model_name $MODEL_NAME \
            --sample_num $SAMPLE_NUM

        echo "[RUN] evaluation_sample.py"
        python src/evaluation_sample.py \
            --mode $MODE \
            --version $VERSION \
            --start_index $START_INDEX \
            --end_index $END_INDEX \
            --model_name $MODEL_NAME \
            --sample_num $SAMPLE_NUM

        echo "==============================="
        echo ">>> [FINISHED] MODEL: $MODEL_NAME"
        echo "==============================="
        echo ""
    done
done

echo "########################################"
echo "#####      ALL MODELS FINISHED     #####"
echo "########################################"

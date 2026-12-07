#!/bin/bash
set -e

MODE="zero_shot"
BATCH_SIZE=1
TEST_DATA_PATH="./data/"
SAMPLE_NUM=1
VERSION='v1'

MODEL_LIST=("gpt-4.1" "gpt-4.1-mini" "gpt-4.1-nano" "meta-llama/llama-3.3-70b-instruct" "meta-llama/llama-3.1-8b-instruct" "gpt-5" "gpt-5-mini" "gpt-5-nano" "openai/gpt-oss-120b" "openai/gpt-oss-20b" "mistralai/mistral-small-3.2-24b-instruct" "google/gemini-2.0-flash-lite-001" "google/gemini-2.0-flash-001" "anthropic/claude-3.5-haiku" "anthropic/claude-3.5-sonnet" "mistral/mistral-large" "o3" "o4-mini")
#("amazon/nova-pro-v1" "amazon/nova-lite-v1" "anthropic/claude-haiku-4.5" "anthropic/claude-sonnet-4.5" "deepseek/deepseek-r1" "deepseek/deepseek-chat" "x-ai/grok-4-fast" "google/gemini-2.5-pro" "google/gemini-2.5-flash")

START_INDEX=0
END_INDEX=251

for MODEL_NAME in "${MODEL_LIST[@]}"; do
    echo "==============================="
    echo "[START] MODEL: $MODEL_NAME"
    echo "==============================="

    echo "[RUN] main.py"
    python -m src.main \
        --mode $MODE \
        --version $VERSION \
        --batch_size $BATCH_SIZE \
        --start_index $START_INDEX \
        --end_index $END_INDEX \
        --test_data_path $TEST_DATA_PATH \
        --model_name $MODEL_NAME \
        --sample_num $SAMPLE_NUM

    echo "[RUN] evaluation.py"
    python src/evaluation.py \
        --mode $MODE \
        --version $VERSION \
        --start_index $START_INDEX \
        --end_index $END_INDEX \
        --model_name $MODEL_NAME

    echo "==============================="
    echo ">>> [FINISHED] MODEL: $MODEL_NAME"
    echo "==============================="
    echo ""
done

echo "########################################"
echo "#####      ALL MODELS FINISHED     #####"
echo "########################################"

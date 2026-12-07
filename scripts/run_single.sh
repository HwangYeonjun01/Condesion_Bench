#!/bin/bash
set -e

# Default values
MODE="zero_shot"
VERSION="v1"
BATCH_SIZE=1
START_INDEX=0
END_INDEX=251
TEST_DATA_PATH="./data/"
MODEL_NAME="gpt-5" 
SAMPLE_NUM=1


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
echo "[DONE] evaluation.py"

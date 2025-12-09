# Default values
MODE="zero_shot"
CONSTRAINT="full"
BATCH_SIZE=1000
START_INDEX=1000
END_INDEX=6197 # basic: 753, candidate: 2259, context: 2510, full: 6197
TEST_DATA_PATH="./data/"
MODEL_NAME="openai/gpt-oss-20b"

echo "[RUN] main.py"
python main.py \
    --mode $MODE \
    --constraint $CONSTRAINT \
    --batch_size $BATCH_SIZE \
    --start_index $START_INDEX \
    --end_index $END_INDEX \
    --test_data_path $TEST_DATA_PATH \
    --model_name $MODEL_NAME 
echo "[DONE] main.py"

# echo "[RUN] evaluation.py"
# python evaluation.py \
#     --mode $MODE \
#     --constraint $CONSTRAINT \
#     --end_index $END_INDEX \
#     --model_name $MODEL_NAME 
# echo "[DONE] evaluation.py"
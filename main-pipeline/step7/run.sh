#!/bin/bash

RANK=${1:-0}

DATA_ROOT="/path/to/muss/data/crop_split"
INPUT_JSONL_PATH="/path/to/muss/Videos/videos_clips/meta_caption_train.jsonl"
OUT_JSONL_PATH="/path/to/muss/Videos/videos_clips/meta_caption_multishot.jsonl"
FINAL_JSONL_PATH="/path/to/muss/Videos/videos_clips/meta_caption_multishot_with_duration.jsonl"
OUT2_JSONL_PATH="/path/to/muss/Videos/videos_clips/meta_caption_multishot_stride2.jsonl"
FINAL2_JSONL_PATH="/path/to/muss/Videos/videos_clips/meta_caption_multishot_stride2_with_duration.jsonl"
MODEL_PATH="/path/to/muss/checkpoints/Qwen3/Qwen3-VL-32B-Instruct"


# python step7/multishot_video_recaptioning.py \
#     --data_root $DATA_ROOT \
#     --input_jsonl $INPUT_JSONL_PATH \
#     --out_jsonl_path $OUT_JSONL_PATH \
#     --model_path $MODEL_PATH \
#     --window_frame_count 160 \
#     --frames_per_shot 4 \
#     --batch_size 32 \
#     --save_freq 10 \
#     --world_size 1 \
#     --rank $RANK \


# python step7/insert_duration.py \
#   --input $OUT_JSONL_PATH \
#   --output $FINAL_JSONL_PATH \
#   --max_frames 160 \
#   --workers 128


# python step7/resample_stride.py \
#     --data_root $DATA_ROOT \
#     --input_jsonl $INPUT_JSONL_PATH \
#     --result_jsonl $OUT_JSONL_PATH \
#     --out_jsonl $OUT2_JSONL_PATH \
#     --window_frame_count 160 \
#     --new_stride 2

# python step7/multishot_video_recaptioning.py \
#     --data_root $DATA_ROOT \
#     --input_jsonl $INPUT_JSONL_PATH \
#     --out_jsonl_path $OUT2_JSONL_PATH \
#     --model_path $MODEL_PATH \
#     --window_frame_count 160 \
#     --frames_per_shot 4 \
#     --batch_size 32 \
#     --save_freq 10 \
#     --stride 2 \
#     --world_size 1 \
#     --rank $RANK \


python step7/insert_duration.py \
  --input $OUT2_JSONL_PATH \
  --output $FINAL2_JSONL_PATH \
  --max_frames 160 \
  --workers 128

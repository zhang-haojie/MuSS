META_FILE_PATH="/path/to/muss/Videos/videos_clips/meta_file_info.jsonl"
VIDEO_FOLDER="/path/to/muss/Videos/videos_clips/data"
SEMANTIC_CONSISTENCY_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_consistency_info.jsonl"
MIN_SEMANTIC_CONSISTENCY_SCORE=0.8
QUALITY_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_quality_info_siglip.jsonl"
MIN_AESTHETIC_SCORE_SIGLIP=4.0
TEXT_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_text_info.jsonl"
MIN_TEXT_SCORE=0.02
MOTION_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_motion_info.jsonl"
MIN_MOTION_SCORE=0.1
MAX_MOTION_SCORE=20

VIDEO_CAPTION_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_caption_info.jsonl"
REWRITTEN_VIDEO_CAPTION_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_caption_info_rewritten.jsonl"
VIDEOCLIPXL_SCORE_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_caption_info_rewritten_videoclipxl.jsonl"
VIDEO_CAPTION_STATUS_PATH="/path/to/muss/Videos/videos_clips/meta_caption_info_with_stats.jsonl"
MIN_VIDEOCLIPXL_SCORE=0.20
TRAIN_SAVED_PATH="/path/to/muss/Videos/videos_clips/meta_caption_train.jsonl"
# Manually download Qwen3-VL to CAPTION_MODEL_PATH.
# This a trade-off between recaption quality and speed.
CAPTION_MODEL_PATH="/path/to/muss/checkpoints/Qwen3/Qwen3-VL-32B-Instruct"
# Manually download meta-llama/Meta-Llama-3.1-70B-Instruct to REWRITE_MODEL_PATH.
# You can also download meta-llama/Meta-Llama-3.1-8B-Instruct Meta-Llama-3-8B-Instruct Meta-Llama-3-70B-Instruct.
REWRITE_MODEL_PATH="/path/to/muss/checkpoints/Llama-3.1-70B-Instruct"


# Use Qwen3-VL to perform recaptioning.
# Adjust the num_workers and batch size parameter based on the machine's computing resources to achieve maximum GPU utilization.
python3 step6/qwen_video_recaptioning.py \
    --video_metadata_path ${META_FILE_PATH} \
    --video_folder ${VIDEO_FOLDER} \
    --model_path ${CAPTION_MODEL_PATH} \
    --saved_path $VIDEO_CAPTION_SAVED_PATH \
    --saved_freq 1 \
    --num_workers 4 \
    --batch_size 64 \
    --semantic_consistency_score_metadata_path $SEMANTIC_CONSISTENCY_SAVED_PATH \
    --min_semantic_consistency_score $MIN_SEMANTIC_CONSISTENCY_SCORE \
    --aesthetic_score_siglip_metadata_path $QUALITY_SAVED_PATH \
    --min_aesthetic_score_siglip $MIN_AESTHETIC_SCORE_SIGLIP \
    --text_score_metadata_path $TEXT_SAVED_PATH \
    --min_text_score $MIN_TEXT_SCORE \
    --motion_score_metadata_path $MOTION_SAVED_PATH \
    --min_motion_score $MIN_MOTION_SCORE \
    --max_motion_score $MAX_MOTION_SCORE \
    --world_size 4 \
    --rank 3


# Rewrite video captions (optional).
python step6/caption_rewrite.py \
    --video_metadata_path $VIDEO_CAPTION_SAVED_PATH \
    --video_path_column "video_path" \
    --batch_size 2048 \
    --model_name $REWRITE_MODEL_PATH \
    --prompt prompt/rewrite.txt \
    --prefix '"rewritten description": ' \
    --answer_template 'your rewritten description here' \
    --max_retry_count 10 \
    --saved_path $REWRITTEN_VIDEO_CAPTION_SAVED_PATH \
    --saved_freq 1


# Compute caption-video alignment (optional).
# Adjust the num_workers and batch size parameter based on the machine's computing resources to achieve maximum GPU utilization.
accelerate launch step6/compute_video_quality.py \
    --video_metadata_path $REWRITTEN_VIDEO_CAPTION_SAVED_PATH \
    --caption_column caption \
    --video_folder $VIDEO_FOLDER \
    --frame_sample_method uniform \
    --num_sampled_frames 8 \
    --metrics VideoCLIPXLScore \
    --num_workers 1 \
    --batch_size 64 \
    --saved_path $VIDEOCLIPXL_SCORE_SAVED_PATH \
    --saved_freq 10


# Compute video frames and duration.
python step6/compute_frames.py \
    --root_dir /path/to/muss/Videos/videos_clips/data \
    --metadata_path $REWRITTEN_VIDEO_CAPTION_SAVED_PATH\
    --saved_path $VIDEO_CAPTION_STATUS_PATH \
    --max_workers 64 


# Get the final train file.
python step6/filter_meta_train.py \
    --caption_metadata_path $VIDEO_CAPTION_STATUS_PATH \
    --video_folder $VIDEO_FOLDER \
    --videoclipxl_score_metadata_path $VIDEOCLIPXL_SCORE_SAVED_PATH \
    --min_videoclipxl_score $MIN_VIDEOCLIPXL_SCORE \
    --saved_path $TRAIN_SAVED_PATH

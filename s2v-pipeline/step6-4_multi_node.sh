#!/bin/bash
# ============================================================
# 多机启动脚本 - step6-4_get_flux-frame.py
# 支持多节点多GPU并行推理，每张GPU启动一个独立进程
# 总切片数 = NUM_NODES * GPUS_PER_NODE
# 用法: bash step6-4_multi_node.sh <node_id>
# ============================================================

set -e

# ---------------------- 参数解析 ----------------------
NUM_NODES=4        # 总节点数（4台机器）
GPUS_PER_NODE=8    # 每台机器的GPU数
TOTAL_PARTS=$((NUM_NODES * GPUS_PER_NODE))  # 32

if [[ $# -ne 1 ]]; then
    echo "用法: bash $0 <node_id>  (node_id: 0-$((NUM_NODES - 1)))"
    exit 1
fi

NODE_ID=$1

if [[ "$NODE_ID" -lt 0 || "$NODE_ID" -ge "$NUM_NODES" ]]; then
    echo "错误: node_id 必须在 0 到 $((NUM_NODES - 1)) 之间，当前值: $NODE_ID"
    exit 1
fi

# ---------------------- 路径配置 ----------------------
# 根据实际情况修改以下路径
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/step6-4_get_flux-frame.py"

# FLUX 模型本地路径
MODEL_PATH="ckpts/FLUX.2-klein-9b-kv"

# 输入输出路径
INPUT_VIDEO_JSON="/path/to/muss/Dataset/Videos/process/step5/merge_final_json/dataset1.json"
INPUT_VIDEO_ROOT="/path/to/muss/Dataset/Videos/process/step0/videos/dataset1"
OUTPUT_IMAGE_FOLDER="/path/to/muss/Dataset/Videos/process/step6/flux-frames-pairs"

# 推理参数（蒸馏模型默认值：4步）
NUM_INFERENCE_STEPS=4
DTYPE="bf16"
MAX_IMAGE_NUM=4

# GC 清理间隔（每处理多少个 key 执行一次 gc.collect）
GC_INTERVAL=50

# 是否启用 torch.compile 加速（首次推理较慢，后续加速30%+）
USE_COMPILE=""  # 如需启用，设为 "--use_compile"

# ---------------------- 启动进程 ----------------------
echo "============================================"
echo "Node ID: ${NODE_ID} / $((NUM_NODES - 1))"
echo "每台机器 GPU 数: ${GPUS_PER_NODE}"
echo "总切片数(total_part): ${TOTAL_PARTS}"
echo "本机负责的切片(part): $((NODE_ID * GPUS_PER_NODE)) ~ $((NODE_ID * GPUS_PER_NODE + GPUS_PER_NODE - 1))"
echo "模型路径: ${MODEL_PATH}"
echo "推理步数: ${NUM_INFERENCE_STEPS}"
echo "============================================"

mkdir -p "${SCRIPT_DIR}/logs"

PIDS=()

for LOCAL_GPU_ID in $(seq 0 $((GPUS_PER_NODE - 1))); do
    PART=$((NODE_ID * GPUS_PER_NODE + LOCAL_GPU_ID))

    echo "[启动] GPU=${LOCAL_GPU_ID}, part=${PART}/${TOTAL_PARTS}"

    CUDA_VISIBLE_DEVICES=${LOCAL_GPU_ID} python "${PYTHON_SCRIPT}" \
        --model_path "${MODEL_PATH}" \
        --input_video_json "${INPUT_VIDEO_JSON}" \
        --input_video_root "${INPUT_VIDEO_ROOT}" \
        --output_image_folder "${OUTPUT_IMAGE_FOLDER}" \
        --num_inference_steps ${NUM_INFERENCE_STEPS} \
        --dtype "${DTYPE}" \
        --max_image_num ${MAX_IMAGE_NUM} \
        --part "${PART}" \
        --total_part "${TOTAL_PARTS}" \
        --gc_interval ${GC_INTERVAL} \
        ${USE_COMPILE} \
        > "${SCRIPT_DIR}/logs/flux_node${NODE_ID}_gpu${LOCAL_GPU_ID}_part${PART}.log" 2>&1 &

    PIDS+=($!)
done

echo "本机已启动 ${#PIDS[@]} 个进程，PID: ${PIDS[*]}"
echo "日志目录: ${SCRIPT_DIR}/logs/"

# ---------------------- 等待所有进程完成 ----------------------
FAIL_COUNT=0
for PID in "${PIDS[@]}"; do
    wait "${PID}" || ((FAIL_COUNT++))
done

if [[ ${FAIL_COUNT} -gt 0 ]]; then
    echo "警告: 有 ${FAIL_COUNT} 个进程执行失败，请检查日志"
    exit 1
else
    echo "所有进程执行完毕！"
fi

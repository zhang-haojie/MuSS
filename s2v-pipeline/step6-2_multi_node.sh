#!/bin/bash
# ============================================================
# 多机启动脚本 - step6-2_get_cross-frame.py
# 总共 6 台机器(node)，每台 8 GPU，每个 GPU 启动一个进程
# 总切片数 = 6 * 8 = 48
# 用法: bash run_step6-2_multi_node.sh <node_id>  (node_id: 0-5)
# ============================================================

set -e

# ---------------------- 参数解析 ----------------------
NUM_NODES=1
GPUS_PER_NODE=8
TOTAL_PARTS=$((NUM_NODES * GPUS_PER_NODE))  # 48

if [[ $# -ne 1 ]]; then
    echo "用法: bash $0 <node_id>  (node_id: 0-5)"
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
PYTHON_SCRIPT="${SCRIPT_DIR}/step6-2_get_cross-frame.py"

INPUT_CLUSTER_JSON="/path/to/muss/Dataset/Videos/process/step6/cross-frames-pairs/cluster_videos.json"
INPUT_VIDEO_JSON_FOLDER="/path/to/muss/Dataset/Videos/process/step5/final_output"
INPUT_VIDEO_ROOT="/path/to/muss/Dataset/Videos/process/step0/videos"
OUTPUT_JSON_FOLDER="/path/to/muss/Dataset/Videos/process/step6/cross-frames-pairs/final_output/"
GME_SCORE_MODEL_PATH="ckpts/gme-Qwen2-VL-7B-Instruct"

# ---------------------- 启动进程 ----------------------
echo "============================================"
echo "Node ID: ${NODE_ID} / $((NUM_NODES - 1))"
echo "每台机器 GPU 数: ${GPUS_PER_NODE}"
echo "总切片数(total_part): ${TOTAL_PARTS}"
echo "本机负责的切片(part): $((NODE_ID * GPUS_PER_NODE)) ~ $((NODE_ID * GPUS_PER_NODE + GPUS_PER_NODE - 1))"
echo "============================================"

mkdir -p "${SCRIPT_DIR}/logs"

PIDS=()

for LOCAL_GPU_ID in $(seq 0 $((GPUS_PER_NODE - 1))); do
    PART=$((NODE_ID * GPUS_PER_NODE + LOCAL_GPU_ID))

    echo "[启动] GPU=${LOCAL_GPU_ID}, part=${PART}/${TOTAL_PARTS}"

    CUDA_VISIBLE_DEVICES=${LOCAL_GPU_ID} python "${PYTHON_SCRIPT}" \
        --input_cluster_json "${INPUT_CLUSTER_JSON}" \
        --input_video_json_folder "${INPUT_VIDEO_JSON_FOLDER}" \
        --input_video_root "${INPUT_VIDEO_ROOT}" \
        --output_json_folder "${OUTPUT_JSON_FOLDER}" \
        --gme_score_model_path "${GME_SCORE_MODEL_PATH}" \
        --part "${PART}" \
        --total_part "${TOTAL_PARTS}" \
        > "${SCRIPT_DIR}/logs/node${NODE_ID}_gpu${LOCAL_GPU_ID}_part${PART}.log" 2>&1 &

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

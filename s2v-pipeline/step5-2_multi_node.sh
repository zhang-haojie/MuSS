#!/bin/bash

# ================= 配置区域 =================
# 总机器数
NUM_NODES=4
# 每台机器的 GPU 数量
GPUS_PER_NODE=8
# 总的分片数 (自动计算: 32)
TOTAL_PARTS=$((NUM_NODES * GPUS_PER_NODE))

# 你的 Python 脚本路径
SCRIPT_PATH="step5-2_get_subject_image.py"
# 日志存放路径
LOG_DIR="logs_step5"

mkdir -p $LOG_DIR

# ================= 参数检查 =================
if [ -z "$1" ]; then
  echo "Usage: bash $0 <NODE_RANK>"
  echo "NODE_RANK is the index of the current machine (0 to $((NUM_NODES - 1)))"
  exit 1
fi

NODE_RANK=$1

if [ "$NODE_RANK" -ge "$NUM_NODES" ]; then
  echo "Error: NODE_RANK ($NODE_RANK) must be less than NUM_NODES ($NUM_NODES)"
  exit 1
fi

echo "Running on Node $NODE_RANK / $((NUM_NODES - 1))"
echo "Total Parts: $TOTAL_PARTS"

# ================= 启动并行任务 =================
# 捕获 Ctrl+C 信号，以便能一次性杀掉所有后台进程
trap 'kill $(jobs -p)' SIGINT

for (( gpu_id=0; gpu_id<GPUS_PER_NODE; gpu_id++ )); do
    # 计算全局唯一的 part ID
    # 例如：Node 0 跑 part 0-7, Node 1 跑 part 8-15
    PART_ID=$((NODE_RANK * GPUS_PER_NODE + gpu_id))

    echo "Launching process on GPU $gpu_id handling Part $PART_ID ..."

    # 核心命令
    # CUDA_VISIBLE_DEVICES=$gpu_id: 确保该进程只能看到这张卡，避免多进程抢占显存
    # nohup ... &: 后台运行
    CUDA_VISIBLE_DEVICES=$gpu_id nohup python $SCRIPT_PATH \
        --part $PART_ID \
        --total_part $TOTAL_PARTS \
        --num_workers 4 \
        > "${LOG_DIR}/node_${NODE_RANK}_gpu_${gpu_id}_part_${PART_ID}.log" 2>&1 &
        
    # 稍微错峰启动，避免瞬间 IO 爆炸
    sleep 5
done

echo "All processes launched on Node $NODE_RANK."
echo "Tail the logs to monitor progress: tail -f ${LOG_DIR}/node_${NODE_RANK}_*.log"

# 等待所有后台任务结束
wait
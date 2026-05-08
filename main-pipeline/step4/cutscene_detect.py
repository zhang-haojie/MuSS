import argparse
import os
import logging
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool, current_process
from tqdm import tqdm

# 假设 TransNetV2 类定义在同级目录的 transnetv2_pytorch.py 中
# 如果是作为包安装，请修改此处 import
try:
    from transnetv2_pytorch import TransNetV2
except ImportError:
    # 为了演示，如果找不到文件，这里定义一个占位符或提醒用户
    print("Warning: Could not import TransNetV2. Please ensure transnetv2_pytorch.py exists.")
    class TransNetV2(torch.nn.Module):
        pass

# 配置 logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 全局变量，用于在进程内缓存模型，避免重复加载权重
global_model = None
global_device = None

def get_duration_str(seconds):
    """辅助函数：将秒数转换为 HH:MM:SS.mmm 格式"""
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return "{:02d}:{:02d}:{:06.3f}".format(int(h), int(m), s)

def load_model(weights_path, device_str):
    """
    加载模型到全局变量。
    在多进程中，每个子进程会拥有自己独立的 global_model。
    """
    global global_model, global_device
    
    if global_model is None:
        if device_str == 'cuda' and torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
        
        model = TransNetV2()
        # 加载权重
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weight file not found at: {weights_path}")
            
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)
        
        global_model = model
        global_device = device
        logger.info(f"Model loaded on {current_process().name} using {device}")

# ================= TransNetV2 Logic =================

def extract_frames_with_opencv(video_path, target_height=27, target_width=48):
    """使用 OpenCV 提取并缩放所有帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")

    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 获取原始宽高用于元数据记录
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (orig_width, orig_height)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize for TransNetV2 input
        frame_resized = cv2.resize(frame_rgb, (target_width, target_height))
        frames.append(frame_resized)

    cap.release()
    return np.array(frames), fps, total_frames, frame_size

def input_iterator(frames):
    """生成 batch 输入"""
    no_padded_frames_start = 25
    no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)

    start_frame = np.expand_dims(frames[0], 0)
    end_frame = np.expand_dims(frames[-1], 0)
    padded_inputs = np.concatenate(
        [start_frame] * no_padded_frames_start +
        [frames] +
        [end_frame] * no_padded_frames_end, 0
    )

    ptr = 0
    while ptr + 100 <= len(padded_inputs):
        out = padded_inputs[ptr:ptr + 100]
        ptr += 50
        yield out[np.newaxis]

def predictions_to_scenes(predictions, threshold=0.5):
    """将概率转换为场景列表 [start_frame, end_frame]"""
    predictions = (predictions > threshold).astype(np.uint8)
    scenes = []
    t_prev = 0
    start = 0
    # i 是帧索引
    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    
    # 处理最后一段
    if t_prev == 0:
        scenes.append([start, len(predictions) - 1])

    if len(scenes) == 0:
        return np.array([[0, len(predictions) - 1]], dtype=np.int32)

    return np.array(scenes, dtype=np.int32)

def run_inference(frames):
    """执行推理"""
    global global_model, global_device
    
    with torch.no_grad():
        predictions = []
        for inp in input_iterator(frames):
            video_tensor = torch.from_numpy(inp).to(global_device)
            # TransNetV2 forward returns (single_frame_pred, all_frame_pred_dict)
            single_frame_pred, all_frame_pred = global_model(video_tensor)
            
            single_frame_pred = torch.sigmoid(single_frame_pred).cpu().numpy()
            predictions.append(single_frame_pred[0, 25:75, 0])
            
        single_frame_pred = np.concatenate(predictions)
        # 截断到实际帧数
        return single_frame_pred[:len(frames)]

# ================= Main Processing Logic =================

def cutscene_detection_star(args):
    return cutscene_detection(*args)

def cutscene_detection(video_path, video_folder, saved_path, weights_path, device_str, threshold=0.5):
    try:
        if os.path.exists(saved_path):
            logger.info(f"{video_path} has been processed.")
            return

        full_video_path = os.path.join(video_folder, video_path)
        
        # 1. 确保模型已加载
        load_model(weights_path, device_str)
        
        # 2. 读取视频并预处理
        # TransNetV2 需要特定尺寸 (27, 48, 3)
        frames, fps, total_frames, frame_size = extract_frames_with_opencv(full_video_path)
        
        if len(frames) == 0:
            logger.warning(f"Video {video_path} has no frames.")
            return

        # 3. 推理
        pred_scores = run_inference(frames)
        
        # 4. 获取场景边界 (Frame Indices)
        scene_indices = predictions_to_scenes(pred_scores, threshold=threshold)
        
        # 5. 格式化输出 (转换为 Timecode)
        timecode_list = []
        for start_frame, end_frame in scene_indices:
            start_time = get_duration_str(start_frame / fps)
            end_time = get_duration_str(end_frame / fps)
            timecode_list.append((start_time, end_time))
        
        duration_str = get_duration_str(total_frames / fps)
        
        # 构造元数据
        meta_scene = [{
            "video_path": video_path,
            "timecode_list": timecode_list,
            "fram_rate": fps,      # 保持原有拼写 'fram_rate' 以兼容下游脚本
            "frame_size": frame_size,
            "duration": duration_str
        }]
        
        # 6. 保存
        if not os.path.exists(Path(saved_path).parent):
            os.makedirs(Path(saved_path).parent, exist_ok=True)
            
        pd.DataFrame(meta_scene).to_json(saved_path, orient="records", lines=True)
        # logger.info(f"Processed {video_path}: {len(timecode_list)} scenes detected.")
        
    except Exception as e:
        logger.warning(f"Cutscene detection with {video_path} failed. Error is: {e}.")
        # 打印详细堆栈以便调试
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cutscene Detection using TransNetV2")
    parser.add_argument(
        "--video_metadata_path", type=str, required=True, help="The path to the video dataset metadata (csv/jsonl)."
    )
    parser.add_argument(
        "--video_path_column",
        type=str,
        default="video_path",
        help="The column contains the video path.",
    )
    parser.add_argument("--video_folder", type=str, default="", help="The video folder.")
    parser.add_argument("--saved_folder", type=str, required=True, help="The save path to the output results.")
    
    # TransNetV2 特有参数
    parser.add_argument("--weights_path", type=str, default="transnetv2-pytorch-weights.pth", 
                        help="Path to TransNetV2 .pth weights file.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for scene change.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu).")
    
    parser.add_argument("--n_jobs", type=int, default=1, help="The number of processes. Suggest 1 if using GPU.")

    args = parser.parse_args()

    # 读取元数据
    metadata_df = pd.read_json(args.video_metadata_path, lines=True)
    video_path_list = metadata_df[args.video_path_column].tolist()

    # 准备输出路径
    saved_path_list = [os.path.join(args.saved_folder, Path(video_path).with_suffix(".jsonl")) for video_path in video_path_list]
    
    # 检查权重文件是否存在
    if not os.path.exists(args.weights_path):
        # 尝试在当前脚本目录寻找
        current_dir_weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transnetv2-pytorch-weights.pth")
        if os.path.exists(current_dir_weights):
            args.weights_path = current_dir_weights
        else:
            logger.error(f"Weights file not found: {args.weights_path}")
            exit(1)

    # 准备参数列表
    # 参数顺序: video_path, video_folder, saved_path, weights_path, device_str, threshold
    args_list = [
        (video_path, args.video_folder, saved_path, args.weights_path, args.device, args.threshold)
        for video_path, saved_path in zip(video_path_list, saved_path_list)
    ]

    # 为了避免 CUDA 在 Fork 模式下的初始化错误，通常建议在 main 中设置 start method
    # torch.multiprocessing.set_start_method('spawn', force=True) 
    # 但是 Pool 默认行为依赖系统，简单起见如果 n_jobs=1，直接循环
    
    if args.n_jobs == 1:
        logger.info("Running in single process mode.")
        for arg in tqdm(args_list):
            cutscene_detection_star(arg)
    else:
        logger.info(f"Running with {args.n_jobs} processes.")
        # 注意：多进程使用 CUDA 需要小心显存和上下文。
        # 如果遇到 CUDA error，请改用 n_jobs=1 或 device='cpu'
        with Pool(args.n_jobs) as pool:
            list(tqdm(pool.imap(cutscene_detection_star, args_list), total=len(video_path_list)))
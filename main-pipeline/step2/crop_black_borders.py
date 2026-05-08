import os
import subprocess
import re
import multiprocessing
from pathlib import Path
from collections import Counter
from multiprocessing import Manager

# ================= 配置区域 =================
# 输入数据的根目录 (用于计算相对路径)
INPUT_ROOT_DIR = "/path/to/muss/Videos/videos_crop_watermark"

# 输出数据的根目录 (保持结构保存到这里)
OUTPUT_ROOT_DIR = "/path/to/muss/Videos/videos_crop_border"

# 视频列表文件路径
VIDEO_LIST_FILE = "/path/to/muss/Videos/videos_crop_watermark/filelist.txt"

# 错误日志保存路径
ERROR_LOG_FILE = "./process_errors.txt"

# 采样频率：每 30 帧（约1秒）检测一次
DETECT_SKIP_INTERVAL = 30 
# 检测最大时长
DETECT_DURATION = 180 
# 最大允许裁切比例
MAX_CROP_RATIO = 0.3
# ===========================================

def get_video_dimensions(input_file):
    """高效获取视频分辨率"""
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height',
        '-of', 'csv=p=0',
        input_file
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        parts = result.stdout.strip().split(',')
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    except Exception:
        pass
    return None, None

def detect_crop_stream(input_file, skip_interval=30, max_detect_sec=180):
    """流式采样检测"""
    vf_filter = f"select='not(mod(n\,{skip_interval}))',cropdetect=24:16:0"
    
    cmd = [
        'ffmpeg', '-hide_banner', '-nostdin',
        '-ss', '3',
        '-t', str(max_detect_sec),
        '-i', input_file,
        '-vf', vf_filter,
        '-f', 'null', '-'
    ]

    try:
        result = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, encoding='utf-8', timeout=60)
        found_crops = re.findall(r'crop=(\d+:\d+:\d+:\d+)', result.stderr)
    except Exception:
        return None

    if not found_crops:
        return None

    valid_candidates = []
    for c in found_crops:
        try:
            w, h, _, _ = map(int, c.split(':'))
            if w > 160 and h > 160: 
                valid_candidates.append(c)
        except:
            pass

    if not valid_candidates:
        return None

    return Counter(valid_candidates).most_common(1)[0][0]

def get_output_path(src_path):
    """根据源路径计算保持结构的目标路径"""
    try:
        # 计算相对路径，例如：2012/filename.mp4
        rel_path = Path(src_path).relative_to(INPUT_ROOT_DIR)
        # 拼接目标路径
        dst_path = Path(OUTPUT_ROOT_DIR) / rel_path
        return dst_path
    except ValueError:
        # 如果源文件不在 INPUT_ROOT_DIR 下，则直接文件名放在 OUTPUT_ROOT_DIR 下
        return Path(OUTPUT_ROOT_DIR) / Path(src_path).name

def process_single_video(args):
    video_path, error_queue = args
    vp = Path(video_path)

    # 1. 计算目标路径并检查是否存在
    dest_path = get_output_path(str(vp))
    
    # 临时文件放在目标文件夹下，确保 atomic rename
    temp_output_file = dest_path.with_suffix(f".tmp{dest_path.suffix}")

    # 确保目标文件夹存在
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        # print(f"Skip (Exists): {dest_path.name}")
        return

    # 2. 获取原始信息
    width, height = get_video_dimensions(str(vp))
    if not width or not height:
        error_queue.put(f"{video_path}\tMetadata Error")
        return

    # 3. 执行流式采样检测
    crop_params = detect_crop_stream(str(vp), skip_interval=DETECT_SKIP_INTERVAL, max_detect_sec=DETECT_DURATION)
    
    should_crop = False
    final_crop = ""
    
    if crop_params:
        try:
            cw, ch, cx, cy = map(int, crop_params.split(':'))
            # 偶数修正
            cw = cw if cw % 2 == 0 else cw - 1
            ch = ch if ch % 2 == 0 else ch - 1
            final_crop = f"{cw}:{ch}:{cx}:{cy}"
            
            # 检查裁切比例
            crop_ratio = 1.0 - (cw * ch) / (width * height)
            
            # 只有当裁切比例安全 且 确实有黑边(>8像素) 时才裁切
            if crop_ratio <= MAX_CROP_RATIO and (abs(cw - width) >= 8 or abs(ch - height) >= 8):
                should_crop = True
            elif crop_ratio > MAX_CROP_RATIO:
                error_queue.put(f"{video_path}\tRatio Warning ({crop_ratio:.2f}) - Copying Original")
        except:
            pass

    # 4. 构建 FFmpeg 命令
    if should_crop:
        # === 方案 A: 需要裁切 (重编码) ===
        cmd = [
            'ffmpeg', '-hide_banner', '-y',
            '-i', str(vp),
            '-vf', f'crop={final_crop}', # 保持原帧率，不强制改fps
            '-c:v', 'libx264',
            '-preset', 'Medium',
            '-crf', '18',
            '-g', '30',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'copy',
            '-movflags', '+faststart',
            '-loglevel', 'error',
            str(temp_output_file)
        ]
        action_log = f"Cropped ({final_crop})"
    else:
        # === 方案 B: 不需要裁切 (直接流复制) ===
        # 为了保证新数据集完整，把原文件复制过去
        cmd = [
            'ffmpeg', '-hide_banner', '-y',
            '-i', str(vp),
            '-c', 'copy', # 视频音频全部直接拷贝，极快
            '-movflags', '+faststart', # 顺便优化一下 web 播放
            '-loglevel', 'error',
            str(temp_output_file)
        ]
        action_log = "Copied (No Crop Needed)"

    # 5. 执行处理
    try:
        # 设置超时：重编码给 10 分钟，直接拷贝给 2 分钟
        timeout_sec = 600 if should_crop else 120
        subprocess.run(cmd, check=True, timeout=timeout_sec)
        
        # 原子重命名
        os.replace(temp_output_file, dest_path)
        print(f"[{action_log}] {rel_path_str(vp)}")
        
    except Exception as e:
        error_queue.put(f"{video_path}\tProcess Failed: {e}")
        if temp_output_file.exists(): os.remove(temp_output_file)

def rel_path_str(p):
    """辅助打印相对路径，若失败返回文件名"""
    try:
        return str(p.relative_to(INPUT_ROOT_DIR))
    except:
        return p.name

def main():
    if not os.path.exists(VIDEO_LIST_FILE):
        print(f"Error: List file not found: {VIDEO_LIST_FILE}")
        return

    # 确保输出目录存在
    Path(OUTPUT_ROOT_DIR).mkdir(parents=True, exist_ok=True)
    # 确保错误日志目录存在
    Path(ERROR_LOG_FILE).parent.mkdir(parents=True, exist_ok=True)

    with open(VIDEO_LIST_FILE, 'r', encoding='utf-8') as f:
        video_paths = [line.strip() for line in f if line.strip()]

    # 进程数控制：CPU核心的一半，最大64 (考虑到 cephfs IO 压力，建议不要设太大)
    proc_num = max(1, min(multiprocessing.cpu_count() // 2, 48))

    with Manager() as manager:
        error_queue = manager.Queue()
        pool_args = [(p, error_queue) for p in video_paths]
        
        print(f"Input Root:  {INPUT_ROOT_DIR}")
        print(f"Output Root: {OUTPUT_ROOT_DIR}")
        print(f"Processing {len(video_paths)} videos with {proc_num} workers...")
        
        with multiprocessing.Pool(proc_num) as pool:
            pool.map(process_single_video, pool_args)

        errors = []
        while not error_queue.empty():
            errors.append(error_queue.get())
        
        if errors:
            with open(ERROR_LOG_FILE, 'w') as ef:
                ef.write('\n'.join(errors))
            print(f"\nFinished with {len(errors)} errors. Log: {ERROR_LOG_FILE}")
        else:
            print("\nFinished successfully.")

if __name__ == "__main__":
    multiprocessing.set_start_method('fork', force=True)
    main()
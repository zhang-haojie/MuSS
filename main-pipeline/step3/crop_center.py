import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

SRC_DIR = "/path/to/muss/Videos/videos-16fps"
DEST_DIR = "/path/to/muss/Videos/videos-crop"
TARGET_W, TARGET_H = 832, 480

# 如果想跑满 CPU，建议设为 CPU核数 / 2 或 CPU核数 / 4。
# 配合 ffmpeg -threads 1 使用效果最佳，吞吐量最大。
THREADS = 32 
LOG_FILE = "crop_failed.log"

def ffmpeg_resize_crop_smart(src, dst):
    if os.path.exists(dst):
        # 可选：检查文件大小是否为0，防止之前的空文件
        if os.path.getsize(dst) > 0:
            return True, "Skipped (Exists)"
    
    # 【核心修复】使用 scale 滤镜的高级用法
    # 1. scale=w:h:force_original_aspect_ratio=increase 
    #    这会确保视频缩放后，宽高都 至少 等于目标尺寸（类似于 object-fit: cover）
    # 2. crop=w:h 
    #    居中裁剪到目标尺寸
    # 3. setsar=1 
    #    防止某些视频由非方形像素导致显示比例错误
    
    vf_cmd = (
        f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=increase,"
        f"crop={TARGET_W}:{TARGET_H},"
        f"setsar=1"
    )
    
    cmd = [
        "ffmpeg",
        "-y",
        "-i", src,
        "-vf", vf_cmd,
        "-c:v", "libx264",
        "-preset", "Medium",
        "-crf", "18",
        '-g', '30',
        '-pix_fmt', 'yuv420p',
        "-c:a", "copy",
        "-threads", "1", 
        "-loglevel", "error",
        dst
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True, ""
    except subprocess.CalledProcessError as e:
        # 捕获 stderr 以便 debug
        err_msg = e.stderr.decode().strip() if e.stderr else "Unknown Error"
        return False, err_msg
    except Exception as e:
        return False, str(e)

def process_one(video_path):
    rel_path = os.path.relpath(video_path, SRC_DIR)
    out_path = os.path.join(DEST_DIR, rel_path)
    out_dir = os.path.dirname(out_path)
    
    # 减少 os.makedirs 的调用频率（虽然开销不大，但在高并发分布式文件系统下是好习惯）
    os.makedirs(out_dir, exist_ok=True)
    
    # 直接交给 ffmpeg 处理缩放逻辑
    success, msg = ffmpeg_resize_crop_smart(video_path, out_path)
    
    if not success:
        # 如果失败，删除可能生成的 0kb 文件
        if os.path.exists(out_path):
            os.remove(out_path)
        return False, f"{video_path}\t{msg}"
    
    return True, video_path

def main(mp4_list_file):
    with open(mp4_list_file) as f:
        video_paths = [line.strip() for line in f if line.strip()]
    
    failed_log = []
    
    print(f"Starting processing with {THREADS} threads...")
    
    with ThreadPoolExecutor(THREADS) as pool:
        futures = {pool.submit(process_one, path): path for path in video_paths}
        
        for future in tqdm(as_completed(futures), total=len(futures)):
            success, info = future.result()
            if not success:
                failed_log.append(info)
                
    if failed_log:
        with open(LOG_FILE, 'w') as f:
            for line in failed_log:
                f.write(line + '\n')
        print(f"Completed with errors! Failed count: {len(failed_log)}. Log: {LOG_FILE}")
    else:
        print("Completed successfully!")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python script.py <mp4_list_file>")
    else:
        main(sys.argv[1])
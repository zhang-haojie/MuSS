import os
import shutil

# 目标文件夹
dst_root = "./missing_videos"
videoid_txt = "./process_errors.txt"

if not os.path.exists(videoid_txt):
    print(f"Error: {videoid_txt} not found.")
    exit()

with open(videoid_txt, "r") as f:
    # 过滤空行
    lines = [line.strip() for line in f if line.strip()]

for line in lines:
    # 1. 清洗数据：按空格分割，取第一部分（即文件路径）
    # 例如：/path/to/video.mp4 Warning... -> /path/to/video.mp4
    src_fp = line.split()[0]
    
    # 2. 检查源文件是否存在
    if not os.path.exists(src_fp):
        print(f"[Not Found] {src_fp}")
        continue

    # 3. 构建目标路径，保持 "年份/文件名" 的结构
    # 获取文件名 (LkCHcg-UOfM.mp4)
    filename = os.path.basename(src_fp)
    # 获取父文件夹名 (2015, 2016, etc.)
    parent_dir = os.path.basename(os.path.dirname(src_fp))
    
    # 组合目标路径: ./missing_videos/2015/LkCHcg-UOfM.mp4
    dst_dir = os.path.join(dst_root, parent_dir)
    dst_fp = os.path.join(dst_dir, filename)

    # 4. 创建文件夹并复制
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    try:
        shutil.move(src_fp, dst_fp)
        print(f"[Copied] {parent_dir}/{filename}")
    except Exception as e:
        print(f"[Error] Failed to copy {filename}: {e}")
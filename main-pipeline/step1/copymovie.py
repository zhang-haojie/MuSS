import os
import shutil

src_root = "/path/to/muss/Videos/videos"
dst_root = "./missing_videos"
video_ext = ".mp4"
videoid_txt = "./missing_videoids.txt"

with open(videoid_txt, "r") as f:
    lines = [line.strip() for line in f if line.strip()]

for rel_path in lines:
    src_fp = os.path.join(src_root, rel_path + video_ext)
    dst_fp = os.path.join(dst_root, rel_path + video_ext)
    dst_dir = os.path.dirname(dst_fp)
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)
    if os.path.exists(src_fp):
        shutil.copy2(src_fp, dst_fp)
        print(f"Copied: {src_fp} -> {dst_fp}")
    else:
        print(f"Not found: {src_fp}")
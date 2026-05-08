import os
import json
import subprocess
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="使用 ffprobe 提取视频帧数和时长并更新到 JSONL 元数据中。")
    
    parser.add_argument(
        "--root_dir", 
        type=str, 
        help="视频数据所在的根目录。"
    )
    parser.add_argument(
        "--metadata_path", 
        type=str, 
        help="输入的 JSONL 元数据文件路径。"
    )
    parser.add_argument(
        "--saved_path", 
        type=str, 
        help="输出的 JSONL 文件路径。"
    )
    parser.add_argument(
        "--max_workers", 
        type=int, 
        default=48,
        help="多进程处理的最大 worker 数量，默认 48。"
    )
    
    return parser.parse_args()

def get_video_info_ffprobe(video_fp):
    if not os.path.isfile(video_fp):
        return None, None
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames,duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        video_fp
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        lines = result.stdout.strip().split('\n')
        frame_count, duration = None, None
        for line in lines:
            if line == '':
                continue
            # 先尝试转成int，如果成功则为frame_count（通常为帧数）
            try:
                value = int(line)
                frame_count = value
            except ValueError:
                # 若失败，尝试转成float，则为duration
                try:
                    value = float(line)
                    duration = value
                except ValueError:
                    pass
        return frame_count, duration
    except Exception as e:
        print(f"ffprobe执行失败: {video_fp}\n{e}")
        return None, None

# 注意：这里增加了 root_dir 作为参数，避免多进程下的全局变量作用域问题
def process(meta, idx, root_dir):
    video_rel_path = meta['video_path'].replace("\\/", "/").replace("\\", "/")
    video_abs_path = os.path.join(root_dir, video_rel_path)
    frame_count, duration = get_video_info_ffprobe(video_abs_path)
    meta['frame_count'] = frame_count
    meta['duration_sec'] = duration
    return idx, meta

def main():
    args = parse_args()
    
    all_metas = []
    with open(args.metadata_path, 'r', encoding='utf-8') as fin:
        for line in fin:
            all_metas.append(json.loads(line))
    
    results = [None] * len(all_metas)
    
    print(f"开始处理 {len(all_metas)} 个视频...")
    print(f"使用 {args.max_workers} 个进程...")
    
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        # 将 args.root_dir 传入 process 函数
        futures = [executor.submit(process, meta, idx, args.root_dir) for idx, meta in enumerate(all_metas)]
        for f in tqdm(as_completed(futures), total=len(futures)):
            idx, meta = f.result()
            results[idx] = meta

    with open(args.saved_path, 'w', encoding='utf-8') as fout:
        for meta in results:
            fout.write(json.dumps(meta, ensure_ascii=False) + '\n')
            
    print(f"已成功存入 {args.saved_path}")

if __name__ == "__main__":
    main()
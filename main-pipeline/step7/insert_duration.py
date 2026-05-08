import argparse
import json
import cv2
import os
import multiprocessing as mp
from tqdm import tqdm

def process_line(task_tuple):
    """
    工作进程函数：处理单行 JSON 字符串
    接收 (行号, 行文本, 最大帧数)，返回 (行号, 处理后的行文本)
    """
    line_num, line, max_frames = task_tuple
    
    try:
        data = json.loads(line.strip())
        video_paths = data.get("video_path_list", [])
        captions = data.get("caption_list", [])
        
        # 确保视频路径数量和描述数量一致
        if len(video_paths) != len(captions):
            return line_num, line + '\n'
        
        total_frames_accumulated = 0
        new_captions = []
        
        for path, caption in zip(video_paths, captions):
            if not os.path.exists(path):
                new_captions.append(caption + " This shot duration is unknown.")
                continue
            
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            
            if fps <= 0:
                new_captions.append(caption + " This shot duration is unknown.")
                continue
            
            # 截断逻辑计算
            if total_frames_accumulated + frame_count > max_frames:
                valid_frames = max_frames - total_frames_accumulated
                valid_frames = max(0, valid_frames)
                duration = valid_frames / fps
                total_frames_accumulated = max_frames
            else:
                duration = frame_count / fps
                total_frames_accumulated += frame_count
            
            duration_text = f" This shot lasts for about {duration:.1f} seconds."
            new_captions.append(caption + duration_text)
            
        data["caption_list"] = new_captions
        return line_num, json.dumps(data, ensure_ascii=False) + '\n'
        
    except Exception as e:
        # 异常容错处理，原样返回该行
        return line_num, line + '\n'

def get_line_generator(file_path, max_frames):
    """生成器：逐行打包任务参数，避免内存溢出"""
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            yield (i, line, max_frames)

def main():
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description="Add video duration to captions in a JSONL file via multiprocessing.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input JSONL file.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output JSONL file.")
    parser.add_argument("--max_frames", type=int, default=320, help="Maximum accumulated frames before truncation (default: 320).")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes. Defaults to (CPU cores - 1).")
    
    args = parser.parse_args()
    
    # 确定进程数
    num_workers = args.workers if args.workers else max(1, mp.cpu_count() - 1)
    
    print(f"--- Configuration ---")
    print(f"Input JSONL : {args.input}")
    print(f"Output JSONL: {args.output}")
    print(f"Max Frames  : {args.max_frames}")
    print(f"Workers     : {num_workers}")
    print(f"---------------------\n")
    
    print("Counting total lines for progress bar...")
    with open(args.input, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    with mp.Pool(processes=num_workers) as pool, \
         open(args.output, 'w', encoding='utf-8') as outfile:
        
        task_generator = get_line_generator(args.input, args.max_frames)
        results = pool.imap(process_line, task_generator, chunksize=100)
        
        for _, result_line in tqdm(results, total=total_lines, desc="Processing"):
            outfile.write(result_line)
            
    print(f"\nProcessing complete! Output saved to: {args.output}")

if __name__ == '__main__':
    main()
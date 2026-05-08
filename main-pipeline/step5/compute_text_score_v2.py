import argparse
import os
import torch
import easyocr
import numpy as np
import pandas as pd
from natsort import natsorted
from tqdm import tqdm

from utils.filter import filter
from utils.logger import logger
from utils.video_utils import extract_frames

def init_ocr_reader(root: str = "~/.cache/easyocr", device: str = "cpu"):
    root = os.path.expanduser(root)
    if not os.path.exists(root):
        os.makedirs(root)
    craft_model = os.path.join(root, "craft_mlt_25k.pth")
    if not os.path.exists(craft_model):
        raise FileNotFoundError(
            f"Missing OCR model: {craft_model}. "
            "Place required model files locally before running."
        )
    ocr_reader = easyocr.Reader(
        lang_list=["en", "ch_sim"],
        gpu=(device == "gpu"),
        recognizer=False,
        verbose=False,
        download_enabled=False,
        model_storage_directory=root,
    )
    return ocr_reader

def triangle_area(p1, p2, p3):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    tri_area = 0.5 * np.abs(x1 * y2 + x2 * y3 + x3 * y1 - x2 * y1 - x3 * y2 - x1 * y3)
    return tri_area

def compute_text_score(video_path, ocr_reader, sample_method="mid", num_sampled_frames=1):
    _, images = extract_frames(video_path, sample_method=sample_method, num_sampled_frames=num_sampled_frames)
    images = [np.array(image) for image in images]

    frame_ocr_area_ratios = []
    for image in images:
        horizontal_list, free_list = ocr_reader.detect(np.asarray(image))
        width, height = image.shape[0], image.shape[1]
        total_area = width * height
        rect_area = 0
        for xmin, xmax, ymin, ymax in horizontal_list[0]:
            if xmax < xmin or ymax < ymin:
                continue
            rect_area += (xmax - xmin) * (ymax - ymin)
        quad_area = 0
        try:
            for points in free_list[0]:
                triangle1 = points[:3]
                quad_area += triangle_area(*triangle1)
                triangle2 = points[3:] + [points[0]]
                quad_area += triangle_area(*triangle2)
        except:
            quad_area = 0
        text_area = rect_area + quad_area
        frame_ocr_area_ratios.append(text_area / total_area)
    text_score = round(np.mean(frame_ocr_area_ratios), 5)
    return text_score

def parse_args():
    parser = argparse.ArgumentParser(description="Compute the text score of the middle frame in the videos.")
    # 原参数
    parser.add_argument("--video_folder", type=str, default="", help="The video folder.")
    parser.add_argument("--video_metadata_path", type=str, default=None, help="The path to the video dataset metadata (csv/jsonl).")
    parser.add_argument("--video_path_column", type=str, default="video_path", help="The column contains the video path.")
    parser.add_argument("--frame_sample_method", type=str, default="mid")
    parser.add_argument("--num_sampled_frames", type=int, default=1, help="num_sampled_frames")
    parser.add_argument("--saved_path", type=str, required=True, help="The save path to the output results (csv/jsonl).")
    parser.add_argument("--saved_freq", type=int, default=1, help="The frequency to save the output results.")
    parser.add_argument("--basic_metadata_path", type=str, default=None, help="The path to the basic metadata (csv/jsonl).")
    parser.add_argument("--min_resolution", type=float, default=0, help="The resolution threshold.")
    parser.add_argument("--min_duration", type=float, default=-1, help="The minimum duration.")
    parser.add_argument("--max_duration", type=float, default=-1, help="The maximum duration.")
    parser.add_argument("--aesthetic_score_metadata_path", type=str, default=None, help="The path to the video quality metadata (csv/jsonl).")
    parser.add_argument("--min_aesthetic_score", type=float, default=4.0, help="The aesthetic score threshold.")
    parser.add_argument("--aesthetic_score_siglip_metadata_path", type=str, default=None, help="The path to the video quality metadata (csv/jsonl).")
    parser.add_argument("--min_aesthetic_score_siglip", type=float, default=4.0, help="The aesthetic score (SigLIP) threshold.")
    parser.add_argument("--motion_score_metadata_path", type=str, default=None, help="The path to the video motion score metadata (csv/jsonl).")
    parser.add_argument("--min_motion_score", type=float, default=2, help="The minimum motion threshold.")
    parser.add_argument("--max_motion_score", type=float, default=999999, help="The maximum motion threshold.")
    parser.add_argument("--semantic_consistency_score_metadata_path", nargs="+", type=str, default=None, help="The path to the semantic consistency metadata (csv/jsonl).")
    parser.add_argument("--min_semantic_consistency_score", type=float, default=0.80, help="The semantic consistency score threshold.")
    # 新加
    parser.add_argument("--rank", type=int, default=0, help="Which chunk to process, starts from 0")
    parser.add_argument("--world_size", type=int, default=1, help="Total number of chunks")
    parser.add_argument("--device", type=str, default="gpu", help="For easyocr: 'cpu' or 'gpu'")

    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    # 读入视频路径
    if args.video_metadata_path.endswith(".csv"):
        video_metadata_df = pd.read_csv(args.video_metadata_path)
    elif args.video_metadata_path.endswith(".jsonl"):
        video_metadata_df = pd.read_json(args.video_metadata_path, lines=True)
    else:
        raise ValueError("The video_metadata_path must end with .csv or .jsonl.")
    video_path_list = video_metadata_df[args.video_path_column].tolist()

    original_video_count = len(video_path_list)
    video_path_list = filter(
        video_path_list,
        basic_metadata_path=args.basic_metadata_path,
        min_resolution=args.min_resolution,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        aesthetic_score_metadata_path=args.aesthetic_score_metadata_path,
        min_aesthetic_score=args.min_aesthetic_score,
        aesthetic_score_siglip_metadata_path=args.aesthetic_score_siglip_metadata_path,
        min_aesthetic_score_siglip=args.min_aesthetic_score_siglip,
        motion_score_metadata_path=args.motion_score_metadata_path,
        min_motion_score=args.min_motion_score,
        max_motion_score=args.max_motion_score,
        semantic_consistency_score_metadata_path=args.semantic_consistency_score_metadata_path,
        min_semantic_consistency_score=args.min_semantic_consistency_score,
        video_path_column=args.video_path_column
    )
    video_path_list = [os.path.join(args.video_folder, video_path) for video_path in video_path_list]

    video_path_list = natsorted(video_path_list)  # 排序保证一致
    filtered_video_count = len(video_path_list)

    # 划分chunk
    total = len(video_path_list)
    per_rank = total // args.world_size
    remainder = total % args.world_size

    # 均匀划分，前 remainder 个rank多一个
    start = args.rank * per_rank + min(args.rank, remainder)
    end = start + per_rank + (1 if args.rank < remainder else 0)
    chunk_video_path_list = video_path_list[start:end]

    # 保存文件名带rank
    single_saved_path = args.saved_path.replace('.csv', f'_part{args.rank}.csv').replace('.jsonl', f'_part{args.rank}.jsonl')

    # resume逻辑，只读取自己rank文件
    processed_video_path_set = set()
    if os.path.exists(single_saved_path):
        if single_saved_path.endswith(".csv"):
            saved_metadata_df = pd.read_csv(single_saved_path)
        elif single_saved_path.endswith(".jsonl"):
            saved_metadata_df = pd.read_json(single_saved_path, lines=True)
        processed_video_path_set = set(saved_metadata_df[args.video_path_column].tolist())
        chunk_video_path_list = [p for p in chunk_video_path_list if os.path.relpath(p, args.video_folder) not in processed_video_path_set]
        logger.info(f"[Rank {args.rank}] Resume from {single_saved_path}: {len(processed_video_path_set)} done, {len(chunk_video_path_list)} left.")

    logger.info(f"Rank {args.rank}: processing {len(chunk_video_path_list)} videos from [{start}, {end}) out of {filtered_video_count} (原始 {original_video_count})")

    # OCR初始化
    ocr_reader = init_ocr_reader(device=args.device)

    result_list = []
    for i, video_path in enumerate(tqdm(chunk_video_path_list)):
        try:
            text_score = compute_text_score(
                video_path,
                ocr_reader,
                sample_method=args.frame_sample_method,
                num_sampled_frames=args.num_sampled_frames,
            )
            video_meta_info = {}
            if args.video_folder == "":
                video_meta_info[args.video_path_column] = video_path
            else:
                video_meta_info[args.video_path_column] = os.path.relpath(video_path, args.video_folder)
            video_meta_info["text_score"] = text_score
            result_list.append(video_meta_info)
        except Exception as e:
            logger.warning(f"[RANK {args.rank}] Compute text score for video {video_path} with error: {e}.")
        # 定期保存
        if args.saved_freq > 0 and (i % args.saved_freq == 0 or i == len(chunk_video_path_list)-1):
            result_df = pd.DataFrame(result_list)
            if single_saved_path.endswith(".csv"):
                if os.path.exists(single_saved_path):
                    saved_df = pd.read_csv(single_saved_path)
                    result_df = pd.concat([saved_df, result_df], ignore_index=True)
                result_df.to_csv(single_saved_path, index=False)
            elif single_saved_path.endswith(".jsonl"):
                if os.path.exists(single_saved_path):
                    saved_df = pd.read_json(single_saved_path, orient="records", lines=True)
                    result_df = pd.concat([saved_df, result_df], ignore_index=True)
                result_df.to_json(single_saved_path, orient="records", lines=True, force_ascii=False)
            logger.info(f"[RANK {args.rank}] Save result to {single_saved_path}.")
            result_list = []
    print(f"[RANK {args.rank}] 过滤前视频数量: {original_video_count}，过滤后视频数量: {filtered_video_count}，实际处理数量: {len(chunk_video_path_list)}")


if __name__ == "__main__":
    main()

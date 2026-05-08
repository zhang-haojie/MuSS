import argparse
import os
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import pandas as pd
import torch
from natsort import natsorted
from tqdm import tqdm
from torch.utils.data import DataLoader
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import numpy as np

from utils.filter import filter
from utils.logger import logger
from utils.video_dataset import VideoDataset, collate_fn


def recaption_batch_video(llm, processor, batch_video_frames, prompt_text, sampling_params):
    llm_inputs = []
    for frames_item in batch_video_frames:
        frames_pil = (
            frames_item if isinstance(frames_item, list) and isinstance(frames_item[0], Image.Image)
            else [Image.fromarray(frame.astype(np.uint8)) for frame in frames_item]
        )
        messages = [{
            "role": "system", "content": "You are a film-director assistant."
        }, {
            "role": "user",
            "content": [
                {"type": "video", "video": frames_pil},
                {"type": "text", "text": prompt_text},
            ]
        }]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            return_video_kwargs=True,
            return_video_metadata=True
        )

        mm_data = {}
        if image_inputs is not None:
            mm_data['image'] = image_inputs
        if video_inputs is not None:
            mm_data['video'] = video_inputs

        llm_inputs.append({
            'prompt': prompt,
            'multi_modal_data': mm_data,
            'mm_processor_kwargs': video_kwargs
        })

    outputs = llm.generate(llm_inputs, sampling_params=sampling_params)
    return [o.outputs[0].text.strip() for o in outputs]


def parse_args():
    parser = argparse.ArgumentParser(description="Recaption videos with Qwen-VL style inputs.")
    parser.add_argument(
        "--video_metadata_path",
        type=str,
        default=None,
        help="The path to the video dataset metadata (csv/jsonl).",
    )
    parser.add_argument(
        "--video_path_column",
        type=str,
        default="video_path",
        help="The column contains the video path (an absolute path or a relative path w.r.t the video_folder).",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="caption",
        help="The column contains the caption.",
    )
    parser.add_argument(
        "--video_folder", type=str, default="", help="The video folder."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        required=False,
        help="The batch size for vllm inference. Adjust according to the number of GPUs to maximize inference throughput.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        required=False,
        help="The number of workers for the video dataset.",
    )
    parser.add_argument("--input_prompt", type=str, default="Describe this video in detail. Don\'t repeat.")
    parser.add_argument(
        "--model_path", type=str, default="/path/to/muss/checkpoints/Qwen3/Qwen3-VL-32B-Instruct"
    )
    parser.add_argument(
        "--frame_sample_method",
        type=str,
        choices=["mid", "uniform", "image"],
        default="uniform",
    )
    parser.add_argument("--num_sampled_frames", type=int, default=8)
    parser.add_argument(
        "--saved_path",
        type=str,
        required=True,
        help="The save path to the output results (csv/jsonl).",
    )
    parser.add_argument(
        "--saved_freq",
        type=int,
        default=1,
        help="The frequency to save the output results.",
    )

    parser.add_argument(
        "--basic_metadata_path", type=str, default=None, help="The path to the basic metadata (csv/jsonl)."
    )
    parser.add_argument("--min_resolution", type=float, default=0, help="The resolution threshold.")
    parser.add_argument("--min_duration", type=float, default=-1, help="The minimum duration.")
    parser.add_argument("--max_duration", type=float, default=-1, help="The maximum duration.")
    parser.add_argument(
        "--aesthetic_score_metadata_path", type=str, default=None, help="The path to the video quality metadata (csv/jsonl)."
    )
    parser.add_argument("--min_aesthetic_score", type=float, default=4.0, help="The aesthetic score threshold.")
    parser.add_argument(
        "--aesthetic_score_siglip_metadata_path", type=str, default=None, help="The path to the video quality metadata (csv/jsonl)."
    )
    parser.add_argument("--min_aesthetic_score_siglip", type=float, default=4.0, help="The aesthetic score (SigLIP) threshold.")
    parser.add_argument(
        "--text_score_metadata_path", type=str, default=None, help="The path to the video text score metadata (csv/jsonl)."
    )
    parser.add_argument("--min_text_score", type=float, default=0.02, help="The text threshold.")
    parser.add_argument(
        "--motion_score_metadata_path", type=str, default=None, help="The path to the video motion score metadata (csv/jsonl)."
    )
    parser.add_argument("--min_motion_score", type=float, default=2, help="The motion threshold.")
    parser.add_argument("--max_motion_score", type=float, default=999999, help="The maximum motion threshold.")
    parser.add_argument(
        "--semantic_consistency_score_metadata_path",
        nargs="+",
        type=str,
        default=None,
        help="The path to the semantic consistency metadata (csv/jsonl)."
    )
    parser.add_argument(
        "--min_semantic_consistency_score", type=float, default=0.80, help="The semantic consistency score threshold."
    )
    parser.add_argument('--rank', type=int, default=0, help="The process rank (for distributed processing).")
    parser.add_argument('--world_size', type=int, default=1, help="Total number of processes.")
    
    args = parser.parse_args()
    return args

def get_ranked_filename(base_path, rank, world_size):
    if world_size == 1:
        return base_path

    if base_path.endswith('.csv'):
        return base_path.replace('.csv', f'.rank{rank}.csv')
    elif base_path.endswith('.jsonl'):
        return base_path.replace('.jsonl', f'.rank{rank}.jsonl')
    else:
        raise ValueError("saved_path/resume_path must end with .csv or .jsonl")

def main():
    args = parse_args()

    saved_path_ranked = get_ranked_filename(args.saved_path, args.rank, args.world_size)

    if args.video_metadata_path.endswith(".csv"):
        video_metadata_df = pd.read_csv(args.video_metadata_path)
    elif args.video_metadata_path.endswith(".jsonl"):
        video_metadata_df = pd.read_json(args.video_metadata_path, lines=True)
    else:
        raise ValueError("The video_metadata_path must end with .csv or .jsonl.")
    video_path_list = video_metadata_df[args.video_path_column].tolist()

    if not (args.saved_path.endswith(".csv") or args.saved_path.endswith(".jsonl")):
        raise ValueError("The saved_path must end with .csv or .jsonl.")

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
        text_score_metadata_path=args.text_score_metadata_path,
        min_text_score=args.min_text_score,
        motion_score_metadata_path=args.motion_score_metadata_path,
        min_motion_score=args.min_motion_score,
        max_motion_score=args.max_motion_score,
        semantic_consistency_score_metadata_path=args.semantic_consistency_score_metadata_path,
        min_semantic_consistency_score=args.min_semantic_consistency_score,
        video_path_column=args.video_path_column
    )
    # Sorting to guarantee the same result for each process.
    video_path_list = natsorted(video_path_list)

    # # 过滤掉无效样本，只保留 video_path_list 里的数据
    # filtered_video_metadata_df = video_metadata_df[video_metadata_df[args.video_path_column].isin(video_path_list)]

    # base, ext = os.path.splitext(args.video_metadata_path)
    # filtered_path = f"{base}_filtered{ext}"

    # if ext == ".csv":
    #     filtered_video_metadata_df.to_csv(filtered_path, index=False)
    # elif ext == ".jsonl":
    #     filtered_video_metadata_df.to_json(filtered_path, orient="records", lines=True)
    # else:
    #     raise ValueError("Unsupported format")
    # # return

    # After natsorted(video_path_list)
    video_path_list_sorted = natsorted(video_path_list)

    # 5. 按 Rank 进行任务切片 (Chunk)
    total_len = len(video_path_list_sorted)
    if args.world_size > 1:
        chunk_size = (total_len + args.world_size - 1) // args.world_size  # ceil div
        start = args.rank * chunk_size
        end = min(start + chunk_size, total_len)
        rank_video_path_list = video_path_list_sorted[start:end]
        logger.info(f"Multi-GPU [Rank {args.rank}]: Assigned [{start}:{end}] ({len(rank_video_path_list)}) videos.")
    else:
        rank_video_path_list = video_path_list_sorted
        logger.info(f"Single-GPU: Assigned all {total_len} videos.")

    # 6. 断点续传逻辑：在当前分配的任务中剔除已处理的视频
    if os.path.exists(saved_path_ranked):
        if saved_path_ranked.endswith(".csv"):
            saved_metadata_df = pd.read_csv(saved_path_ranked)
        elif saved_path_ranked.endswith(".jsonl"):
            saved_metadata_df = pd.read_json(saved_path_ranked, lines=True)
            
        saved_video_path_list = saved_metadata_df[args.video_path_column].tolist()
        
        rank_video_path_list = list(set(rank_video_path_list).difference(set(saved_video_path_list)))
        rank_video_path_list = natsorted(rank_video_path_list)
        logger.info(f"[Rank {args.rank}] Resume from {saved_path_ranked}: {len(saved_video_path_list)} processed and {len(rank_video_path_list)} remaining to be processed.")

    video_dataset = VideoDataset(
        dataset_inputs={args.video_path_column: rank_video_path_list}, # 👈 修改为基于 Rank 和断点过滤后的列表
        video_path_column=args.video_path_column,
        video_folder=args.video_folder,
        sample_method=args.frame_sample_method,
        num_sampled_frames=args.num_sampled_frames
    )
    video_loader = DataLoader(video_dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_fn)

    # Initialize the vllm inference pipeline.
    CUDA_VISIBLE_DEVICES = os.getenv("CUDA_VISIBLE_DEVICES", None)
    tensor_parallel_size = torch.cuda.device_count() if CUDA_VISIBLE_DEVICES is None else len(CUDA_VISIBLE_DEVICES.split(","))
    logger.info(f"Automatically set tensor_parallel_size={tensor_parallel_size} based on the available devices.")

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=tensor_parallel_size,
        limit_mm_per_prompt={"image": 10, "video": 10},
        gpu_memory_utilization=0.9
    )
    processor = AutoProcessor.from_pretrained(args.model_path)

    # temperature=0.1 和 top_p=0.001 组合接近贪心解码，极大降低幻觉。
    # max_tokens 保持 1024 足够容纳详细的长描述。
    sampling_params = SamplingParams(
        temperature=0.1, 
        top_p=0.001, 
        repetition_penalty=1.05, 
        max_tokens=1024
    )

    result_dict = {args.video_path_column: [], args.caption_column: []}
    for idx, batch in enumerate(tqdm(video_loader)):
        if len(batch) > 0:
            batch_video_path = batch["path"]
            batch_frame = batch["sampled_frame"]  # [batch_size, num_sampled_frames, H, W, C] or list of PIL
            # Ensure frames are numpy arrays or PIL lists per item
            # If collate_fn returns a numpy array of shape [B, F, H, W, C], split along batch
            if isinstance(batch_frame, np.ndarray) and batch_frame.ndim == 5:
                batch_frames_list = [batch_frame[i] for i in range(batch_frame.shape[0])]
            elif isinstance(batch_frame, list):
                batch_frames_list = batch_frame
            else:
                raise ValueError("Unsupported frame format from VideoDataset/collate_fn.")

            batch_caption = recaption_batch_video(
                llm=llm,
                processor=processor,
                batch_video_frames=batch_frames_list,
                prompt_text=args.input_prompt,
                sampling_params=sampling_params
            )

            if args.video_folder == "":
                saved_video_path_list = batch_video_path
            else:
                saved_video_path_list = [os.path.relpath(video_path, args.video_folder) for video_path in batch_video_path]
            result_dict[args.video_path_column].extend(saved_video_path_list)
            result_dict[args.caption_column].extend(batch_caption)
        
        if idx % args.saved_freq == 0 or idx == len(video_loader) - 1:
            result_df = pd.DataFrame(result_dict)

            # Append is not supported (oss).
            if saved_path_ranked.endswith(".csv"):
                if os.path.exists(saved_path_ranked):
                    saved_df = pd.read_csv(saved_path_ranked)
                    result_df = pd.concat([saved_df, result_df], ignore_index=True)
                result_df = result_df.iloc[natsorted(result_df.index, key=lambda x: result_df.loc[x, args.video_path_column])]
                result_df.to_csv(saved_path_ranked, index=False)
            elif saved_path_ranked.endswith(".jsonl"):
                if os.path.exists(saved_path_ranked):
                    saved_df = pd.read_json(saved_path_ranked, orient="records", lines=True)
                    result_df = pd.concat([saved_df, result_df], ignore_index=True)
                result_df = result_df.iloc[natsorted(result_df.index, key=lambda x: result_df.loc[x, args.video_path_column])]
                result_df.to_json(saved_path_ranked, orient="records", lines=True, force_ascii=False)
            logger.info(f"[Rank {args.rank}] Save result to {saved_path_ranked}.")
            result_dict = {args.video_path_column: [], args.caption_column: []}
            

if __name__ == "__main__":
    main()
import argparse
import os
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import cv2
import json
import re
from collections import defaultdict
from tqdm import tqdm

import torch
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import numpy as np

import argparse

def parse_args():
    parser = argparse.ArgumentParser("Multi-shot group video caption (Qwen3VL style, JSONL input)")
    
    parser.add_argument("--data_root", type=str, required=True, 
                        help="The root directory of the video data (e.g., crop_split).")
    parser.add_argument("--input_jsonl", type=str, required=True, 
                        help="JSONL: one video record per line, must include video_path and caption.")
    parser.add_argument("--out_jsonl_path", type=str, required=True, 
                        help="The path to save the multishot caption output JSONL.")
    parser.add_argument("--model_path", type=str, required=True, 
                        help="The path to the model checkpoint.")
    
    parser.add_argument("--window_frame_count", type=int, default=320, help="Group roughly this many frames per window")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--frames_per_shot", type=int, default=4, help="How many frames to extract per shot")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--save_freq", type=int, default=10, help="How many groups to process before saving")

    parser.add_argument("--world_size", type=int, default=1, help="Total workers (for manual chunking, multi-node)")
    parser.add_argument("--rank", type=int, default=0, help="Current worker rank (for manual chunking, multi-node)")

    return parser.parse_args()

def group_jsonl_by_folder(jsonl_path, data_root):
    groups = defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            item = json.loads(line)
            
            # 1. 兼容新旧格式：获取路径和文本
            raw_path = item.get("file_path", item.get("video_path"))
            raw_text = item.get("text", item.get("caption"))
            
            # 2. 处理绝对路径与相对路径
            if os.path.isabs(raw_path):
                # 如果已经是绝对路径（如新格式），直接使用
                video_path = raw_path
            else:
                # 如果是相对路径（如旧格式），与 data_root 拼接
                video_path = os.path.join(data_root, raw_path)
            
            # 统一写回原有字段，保证下游代码（如抽帧和传入LLM）无需任何修改
            item["video_path"] = video_path
            item["caption"] = raw_text
            
            # 3. 优化分组逻辑：直接使用文件所在的父目录作为 group key
            # 这样无论绝对路径还是相对路径，同一目录下的 clip (如 0-0MyjmphsA_0.mp4, 0-0MyjmphsA_1.mp4) 都会被正确分到一组
            folder = os.path.dirname(video_path)
            
            groups[folder].append(item)
            
    for k in groups:
        # 按照视频文件名中的数字排序（如0.mp4, 1.mp4, 2.mp4...），而不是字符串排序
        # 改进排序逻辑：提取文件名中的数字部分进行排序
        def extract_number_from_path(path):
            # 从文件路径中提取数字部分
            filename = os.path.basename(path)
            # 匹配文件名开头的数字或文件名中的连续数字
            match = re.search(r'(\d+)(?:\.(mp4|avi|mov|mkv))?$', filename)
            if match:
                return int(match.group(1))
            # 如果无法匹配数字，返回一个很大的数字确保排在最后
            return 999999
        
        groups[k].sort(key=lambda x: extract_number_from_path(x["video_path"]))
        
    return groups

def extract_n_frames(video_path, n=1, limit_frames=None):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0 or n <= 0:
        cap.release()
        return []
    
    # 如果指定了 limit_frames 且小于总帧数，则限制抽帧范围，实现完美截断
    if limit_frames is not None and limit_frames < total_frames:
        total_frames = limit_frames
        
    # 均匀抽取，不重复
    frame_indices = np.linspace(0, total_frames - 1, n, dtype=int)
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        frames.append(pil_img)
    cap.release()
    return frames

def clean_caption_line(line):
    # 去除编号等
    line = re.sub(r'^(?:\d+\.\s*|Shot\s*\d+\s*:?\s*)', '', line, flags=re.I)
    line = re.sub(r'^\*+|\*+$', '', line)
    return line.strip()

def load_completed_groups(out_jsonl_path):
    """读取已经完成的group（用于断点续传）"""
    existed = set()
    if not os.path.exists(out_jsonl_path):
        return existed
    with open(out_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                # 用shots列表作为唯一hash
                existed.add(tuple(item.get("video_path_list", [])))
            except Exception:
                continue
    return existed

def get_ranked_filename(base_path, rank, world_size):
    """根据 world_size 决定是否在文件名中加入 rank 信息"""
    if world_size == 1:
        return base_path
    
    file_root, file_ext = os.path.splitext(base_path)
    return f"{file_root}.rank{rank}{file_ext}"

def main():
    args = parse_args()

    # == 任务准备 ==
    groups = group_jsonl_by_folder(args.input_jsonl, args.data_root)

    video_tasks = []
    frame_target = args.window_frame_count
    stride = args.stride

    for group_key, items in groups.items():
        shots_len = len(items)
        starts = range(0, shots_len, stride)
        
        for start in starts:
            cur_group = []
            cur_frame_sum = 0
            
            for i in range(start, shots_len):
                # 浅拷贝字典，以便我们可以在不影响其他窗口的情况下修改 effective_frame_count
                shot = items[i].copy()
                clip_frames = shot.get("frame_count", 0)
                frames_needed = frame_target - cur_frame_sum
                
                # 限制最大 shot 数量不超过 10 个
                if len(cur_group) >= 10:
                    break
                    
                if clip_frames <= frames_needed:
                    # 空间足够，完整放入
                    shot["effective_frame_count"] = clip_frames
                    cur_group.append(shot)
                    cur_frame_sum += clip_frames
                else:
                    # 发生截断：当前 clip 比窗口剩余空间大
                    if frames_needed < 32:
                        # 碎片太短（防抖），直接丢弃该碎片并结束当前窗口的构建
                        break 
                        
                    # 截断部分有效，保留它
                    shot["effective_frame_count"] = frames_needed
                    cur_group.append(shot)
                    cur_frame_sum += frames_needed
                    break # 窗口刚好填满，退出循环
                    
            # 只要收集到了 clip 就保留（包括尾部的 clip）
            if cur_group:
                if len(cur_group) > 1:
                    video_tasks.append(cur_group)
                
                # 修复逻辑：只有当当前窗口确实包含了该组的最后一个 shot 时，才停止后续的滑窗
                # 避免因碎片截断或数量限制导致的提前退出
                if cur_group[-1]["video_path"] == items[-1]["video_path"]:
                    break
    print(f"总任务数(帧数滑窗): {len(video_tasks)}")

    # == 任务分片 (Chunk) ==
    world_size = args.world_size
    rank = args.rank
    total_len = len(video_tasks)

    if world_size > 1:
        chunk_size = (total_len + world_size - 1) // world_size  # 向上取整
        start = rank * chunk_size
        end = min(start + chunk_size, total_len)
        my_video_tasks = video_tasks[start:end]
        print(f"Multi-GPU [Rank {rank}]: 分配任务范围 [{start}:{end}] (共 {len(my_video_tasks)} 组).")
    else:
        my_video_tasks = video_tasks
        print(f"Single-GPU: 分配所有任务 (共 {total_len} 组).")

    # == 确定输出文件名 (区分单卡与多卡) ==
    out_jsonl_path = get_ranked_filename(args.out_jsonl_path, rank, world_size)

    # == 断点续传逻辑：载入已完成并提前过滤 ==
    completed_set = load_completed_groups(out_jsonl_path)
    print(f"Rank {rank}: 已完成组数 {len(completed_set)}")

    # 在执行前，剔除掉已经处理过的 group
    pending_tasks = []
    for group in my_video_tasks:
        shots = tuple(item["video_path"] for item in group)
        if shots not in completed_set:
            pending_tasks.append(group)
            
    my_video_tasks = pending_tasks
    total_tasks = len(my_video_tasks)
    print(f"Rank {rank}: 剔除已完成后，剩余待处理任务数: {total_tasks}")

    # == 初始化模型 ==
    tensor_parallel_size = torch.cuda.device_count()
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=tensor_parallel_size,
        limit_mm_per_prompt={"image": 30, "video": 30},
        gpu_memory_utilization=0.9
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    sampling_params = SamplingParams(temperature=0.2, top_p=1.0, repetition_penalty=1.05, max_tokens=2048)

    batch_size = args.batch_size
    save_freq = args.save_freq
    outputs_buffer = []
    num_output = 0

    for batch_idx in tqdm(range(0, total_tasks, batch_size)):
        batch_tasks = my_video_tasks[batch_idx:batch_idx + batch_size]
        llm_inputs = []
        group_shots_list = []

        for group_items in batch_tasks:
            shots = tuple(item["video_path"] for item in group_items)

            frames_per_shot = args.frames_per_shot
            frames_group = [
                extract_n_frames(
                    item["video_path"], 
                    frames_per_shot, 
                    limit_frames=item.get("effective_frame_count")
                ) for item in group_items
            ]

            caps = [item["caption"] for item in group_items]
            user_content = []
            for i, shot_frames in enumerate(frames_group):
                caption = re.sub(r'\s+', ' ', caps[i]).strip()
                user_content.append({"type": "video", "video": shot_frames})
                user_content.append({"type": "text", "text": f"Shot {i+1}: {caption}"})
            user_content.append({"type": "text", "text": (
                f"The following are {len(frames_group)} shots from the same scene or sequence in a film. "
                "Each shot has an initial description. Please globally refine and adjust the captions for all shots according to these rules:\n"
                "1. Introduce each character, object, or location only the first time they appear. For subsequent shots, refer to previously mentioned people or objects using clear pronouns or descriptors to avoid repetition and ambiguity.\n"
                "2. Maintain consistent references throughout (e.g., if a man is introduced as \"a technician in a red jacket\", later simply refer to him as \"the technician\" or \"he\" as appropriate).\n"
                "3. Preserve all important details, making sure the overall narrative is smooth and coherent.\n"
                "Return your output in the following format, one caption per shot, numbered in order:\n"
                f"Shot 1: [caption]\nShot 2: [caption]\n...\nShot {len(frames_group)}: [caption]\n"
                "For example:\n"
                "Shot 1: In a dimly lit garage, a technician in a red jacket and yellow shirt stands beside his colleague, both facing a man whose back is to the camera.\n"
                "Shot 2: The technician, now holding a keychain, smiles broadly at the man in front of him, while his colleague with sunglasses grins.\n"
                "Shot 3: All three men stand together at the workshop entrance, illuminated by harsh lighting, their expressions tense."
            )})
            messages = [
                {"role": "system", "content": "You are a film-director assistant."},
                {"role": "user", "content": user_content}
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages,
                image_patch_size=processor.image_processor.patch_size,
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
            group_shots_list.append(shots)

        if len(llm_inputs) == 0:
            continue

        outputs = llm.generate(llm_inputs, sampling_params=sampling_params)

        for out, shots in zip(outputs, group_shots_list):
            result_txt = out.outputs[0].text.strip()
            lines = [line.strip() for line in result_txt.splitlines() if line.strip()]
            lines = [clean_caption_line(line) for line in lines]
            if len(lines) != len(shots):
                print(f"警告: {shots} 输出caption条数为{len(lines)} != {len(shots)}，跳过")
                continue
            cap_list = lines[:len(shots)]
            out_item = {
                "video_path_list": list(shots),
                "caption_list": cap_list
            }
            outputs_buffer.append(out_item)
            num_output += 1

        if num_output % save_freq == 0 and outputs_buffer:
            with open(out_jsonl_path, "a", encoding="utf-8") as f:
                for jitem in outputs_buffer:
                    f.write(json.dumps(jitem, ensure_ascii=False) + "\n")
            completed_set.update(tuple(jitem["video_path_list"]) for jitem in outputs_buffer)
            print(f"Rank{rank} 已保存 {num_output}组至 {out_jsonl_path}")
            outputs_buffer = []

    if outputs_buffer:
        with open(out_jsonl_path, "a", encoding="utf-8") as f:
            for jitem in outputs_buffer:
                f.write(json.dumps(jitem, ensure_ascii=False) + "\n")
        print(f"Rank{rank} 最终保存 {num_output}组至 {out_jsonl_path}")

    print(f"Rank{rank} 完成 group数: {num_output}")


if __name__ == "__main__":
    main()
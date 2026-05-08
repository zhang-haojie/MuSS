import argparse
import os
import json
import torch
import traceback
from tqdm import tqdm
from torch.utils.data import DataLoader
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from utils.video_dataset import VideoDataset, collate_fn

os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

# ==========================================
# 1. 配置与 Prompt
# ==========================================
INPUT_PROMPT = (
    "Please generate a comprehensive caption for the following video, describing various aspects, including but not limited to: "
    "1. The main theme and setting of the image (such as location, time of day, weather conditions, etc.) "
    "2. Key objects and their characteristics (such as color, shape, size, etc.) "
    "3. Relationships and interactions between objects (such as positioning, actions, etc.) "
    "4. Any people present and their emotions or activities (such as expressions, postures, etc.) "
    "5. Background and environmental details (such as architecture, natural scenery, etc.) "
    "6. Motion of the Subject: The movement of people or objects in the video. Use verbs that describe movement. "
    "7. Camera motion control: zoom in, zoom out, push in, pull out, pan right, pan left, truck right, truck left, tilt up, tilt down, pedestal up, pedestal down, arc shot,  tracking shot, static shot, and handheld shot. "
    'Do not describe imagined content. Only describe what can be determined from the video. Avoid listing things. Do not use abstract concepts (love, hate, justice, infinity, joy) as subjects. Use concrete nouns (human, cup, dog, planet, headphones) for more accurate results. Use verbs to describe the movement and changes of the subject or people. Write your prompts in plain, conversational language. Start your description directly with the main subject, typically a noun. Without "\n", subheading and title. '
    "Please describe the content of the video and the changes that occur, in chronological order:"
)

# ==========================================
# 2. 核心推理逻辑
# ==========================================
def recaption_batch_video(llm, processor, batch_video_frames, prompt_text, sampling_params):
    """
    执行 Batch 推理，生成视频描述。
    """
    llm_inputs = []
    
    for frames_pil in batch_video_frames:
        # 构造对话消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames_pil},
                    {"type": "text", "text": prompt_text},
                ]
            }
        ]
        
        # 应用 Chat Template
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # 处理视觉信息 (关键：包含 metadata 和 patch_size)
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

    # 执行生成
    outputs = llm.generate(llm_inputs, sampling_params=sampling_params, use_tqdm=False)
    return [o.outputs[0].text.strip() for o in outputs]

# ==========================================
# 3. 参数解析
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Batch Video Captioning with Qwen-VL and vLLM")
    parser.add_argument(
        "--model_id_or_path",
        type=str,
        default="/path/to/muss/checkpoints/Qwen3/Qwen3-VL-32B-Instruct",
    )    
    parser.add_argument(
        "--input_video_json",
        type=str,
        default="/path/to/muss/Dataset/Videos/process/step0/merge_final_json/dataset1.json",
    )
    parser.add_argument(
        "--input_video_root", type=str, default="/path/to/muss/Dataset/Videos/process/step0/videos"
    )

    parser.add_argument(
        "--output_json_folder",
        type=str,
        default="/path/to/muss/Dataset/Videos/process/step3/final_output/dataset1",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")    
    parser.add_argument("--part", type=int, default=2, help="Current job part index")
    parser.add_argument("--total_part", type=int, default=4, help="Total number of job parts")
    
    return parser.parse_args()

# ==========================================
# 4. 主程序
# ==========================================
def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Step 1: 加载元数据并分片
    # ------------------------------------------------------------------
    print(f"Loading metadata from {args.input_video_json}...")
    with open(args.input_video_json, "r") as f:
        origin_video_data = json.load(f)
    
    all_keys = sorted(list(origin_video_data.keys()))
    my_keys = all_keys[args.part :: args.total_part]
    
    print(f"Total videos: {len(all_keys)}. Assigned to Rank {args.part}/{args.total_part}: {len(my_keys)}")

    # ------------------------------------------------------------------
    # Step 2: 过滤已处理文件 (优化版)
    # ------------------------------------------------------------------
    os.makedirs(args.output_json_folder, exist_ok=True)
    
    print("Scanning existing outputs...")
    existing_files = {entry.name for entry in os.scandir(args.output_json_folder) if entry.name.endswith("_step3.json")}
    
    dataset_inputs = {"video_path": [], "video_key": []}
    
    print("Filtering tasks...")
    for k in my_keys:
        # 跳过已存在
        if f"{k}_step3.json" in existing_files:
            continue
            
        # 收集任务
        rel_path = origin_video_data[k]["metadata"]["path"]
        dataset_inputs["video_path"].append(rel_path)
        dataset_inputs["video_key"].append(k)

    task_count = len(dataset_inputs["video_key"])
    print(f"Pending tasks: {task_count}")
    
    if task_count == 0:
        print("All tasks completed. Exiting.")
        return

    # ------------------------------------------------------------------
    # Step 3: 初始化 Dataset 与 Loader
    # ------------------------------------------------------------------
    # 复用 VideoDataset，利用 text_column 传递 video_key
    video_dataset = VideoDataset(
        dataset_inputs=dataset_inputs,
        video_folder=args.input_video_root,
        video_path_column="video_path",
        text_column="video_key",   # <--- Pass key as text
        sample_method="uniform",
        num_sampled_frames=16
    )

    video_loader = DataLoader(
        video_dataset, 
        batch_size=args.batch_size, 
        num_workers=args.num_workers, 
        collate_fn=collate_fn,
        shuffle=False
    )

    # ------------------------------------------------------------------
    # Step 4: 模型初始化
    # ------------------------------------------------------------------
    print(f"Loading model: {args.model_id_or_path}")
    tensor_parallel_size = torch.cuda.device_count()
    
    llm = LLM(
        model=args.model_id_or_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=0.9,
        limit_mm_per_prompt={"image": 20, "video": 10},
    )
    processor = AutoProcessor.from_pretrained(args.model_id_or_path)

    sampling_params = SamplingParams(
        temperature=0.1,
        top_p=0.001,
        repetition_penalty=1.05,
        max_tokens=512,
    )

    # ------------------------------------------------------------------
    # Step 5: 推理循环
    # ------------------------------------------------------------------
    for batch in tqdm(video_loader, desc=f"Rank {args.part}"):
        if not batch: 
            continue
            
        # 从 Dataset 获取数据 (注意：key 存储在 text 字段中)
        batch_keys = batch["text"] 
        batch_frames = batch["sampled_frame"] # List[List[PIL.Image]]

        try:
            # 批量生成
            captions = recaption_batch_video(
                llm, processor, batch_frames, INPUT_PROMPT, sampling_params
            )
            
            # 保存结果
            for i, key in enumerate(batch_keys):
                generated_text = captions[i]
                
                # 复制原始元数据并更新
                item_data = origin_video_data[key].copy()
                item_data["metadata"]["face_cap_qwen"] = generated_text
                
                save_path = os.path.join(args.output_json_folder, f"{key}_step3.json")
                with open(save_path, "w") as f:
                    json.dump(item_data, f, indent=4)
                    
        except Exception:
            print(f"[Error] Failed to process batch keys: {batch_keys}")
            traceback.print_exc()

    print("Done.")

if __name__ == "__main__":
    main()
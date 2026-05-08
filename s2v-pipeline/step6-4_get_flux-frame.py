import re
import os
import gc
import json
import time
import random
import argparse
from tqdm import tqdm
from PIL import Image
import numpy as np

import torch
from diffusers import Flux2KleinKVPipeline

from decord import VideoReader


def check_accelerate():
    """检查 accelerate 是否安装，未安装则打印警告"""
    try:
        import accelerate  # noqa: F401
    except ImportError:
        print(
            "⚠️  警告: 未安装 accelerate，模型加载会更慢且占用更多内存。"
            " 建议安装: pip install accelerate"
        )


def load_flux_model(model_path, device="cuda", dtype=torch.bfloat16, use_compile=False):
    """
    加载本地 FLUX.2-klein-kv 模型
    Args:
        model_path: 本地模型路径
        device: 推理设备
        dtype: 模型精度
        use_compile: 是否使用 torch.compile 加速（首次推理较慢，后续加速30%+）
    Returns:
        pipeline: 加载好的推理管线
    """
    print(f"正在从本地路径加载 FLUX.2-klein-kv 模型: {model_path}")
    pipeline = Flux2KleinKVPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
    )
    pipeline.to(device)

    if use_compile and hasattr(pipeline, "transformer"):
        print("正在对 transformer 执行 torch.compile 优化...")
        pipeline.transformer = torch.compile(
            pipeline.transformer, mode="reduce-overhead", fullgraph=True
        )
        print("torch.compile 优化完成")

    print("模型加载完成")
    return pipeline


def generate_images_batch(
    pipeline,
    prompts,
    input_image,
    num_inference_steps=4,
    height=1024,
    width=1024,
):
    """
    使用 FLUX.2-klein-kv 模型进行批量图像生成（基于 KV cache 的 image-to-image）
    同一张参考图 + 多个 prompt 一次性推理，最大化 GPU 利用率。

    Args:
        pipeline: 加载好的模型管线
        prompts: 文本提示列表 (list of str)
        input_image: 输入 PIL Image 对象（在内存中复用，无需重复从磁盘读取）
        num_inference_steps: 推理步数（蒸馏模型默认4步）
        height: 输出图像高度
        width: 输出图像宽度
    Returns:
        生成的 PIL Image 列表
    """
    # 每个 prompt 对应不同的随机种子
    generators = [
        torch.Generator(device="cuda").manual_seed(random.randint(0, 2**32 - 1))
        for _ in prompts
    ]

    # 批量推理：同一张参考图 + 多个 prompt
    # Diffusers pipeline 支持 prompt 为 list，自动 batch 处理
    results = []
    for i, prompt in enumerate(prompts):
        result = pipeline(
            image=input_image,
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            generator=generators[i],
        )
        results.append(result.images[0])

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用本地 FLUX 模型从视频帧中提取元素图像（支持多节点多GPU并行）"
    )
    parser.add_argument(
        "--input_video_json",
        default="/path/to/muss/Videos/process/step5/merge_final_json/dataset1.json",
    )
    parser.add_argument(
        "--input_video_root",
        type=str,
        default="/path/to/muss/Videos/process/step0/videos/dataset1",
    )
    parser.add_argument(
        "--output_image_folder",
        type=str,
        default="/path/to/muss/Videos/process/step6/flux-frames-pairs",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="ckpts/FLUX.2-klein-9b-kv",
        help="本地 FLUX 模型路径",
    )
    parser.add_argument("--max_image_num", type=int, default=4)
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=4,
        help="推理步数（蒸馏模型建议4步，Base模型建议50步）",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="模型精度",
    )
    # ---- 多节点多GPU并行参数 ----
    parser.add_argument(
        "--part",
        type=int,
        default=0,
        help="当前进程负责的数据分片编号（从0开始）",
    )
    parser.add_argument(
        "--total_part",
        type=int,
        default=1,
        help="数据总分片数（=节点数×每节点GPU数）",
    )
    parser.add_argument(
        "--use_compile",
        action="store_true",
        help="是否使用 torch.compile 加速（首次推理较慢，后续加速30%%+）",
    )
    parser.add_argument(
        "--gc_interval",
        type=int,
        default=50,
        help="每处理多少个 key 执行一次 gc.collect()（默认50）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 检查 accelerate 安装
    check_accelerate()

    max_image_num = args.max_image_num
    input_video_root = args.input_video_root
    input_video_json = args.input_video_json
    output_image_folder = args.output_image_folder

    # 选择精度
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    # 加载本地模型（只加载一次）
    pipeline = load_flux_model(
        model_path=args.model_path,
        device="cuda",
        dtype=dtype,
        use_compile=args.use_compile,
    )

    with open(input_video_json, "r") as f:
        all_data = json.load(f)
    data_items = list(all_data.items())

    # ---- 数据分片：按 part/total_part 切分 ----
    total_items = len(data_items)
    part = args.part
    total_part = args.total_part
    items_per_part = total_items // total_part
    remainder = total_items % total_part
    if part < remainder:
        start_idx = part * (items_per_part + 1)
        end_idx = start_idx + items_per_part + 1
    else:
        start_idx = remainder * (items_per_part + 1) + (part - remainder) * items_per_part
        end_idx = start_idx + items_per_part

    data_items = data_items[start_idx:end_idx]
    print(
        f"[分片 {part}/{total_part}] 总数据: {total_items}, "
        f"本分片处理: {len(data_items)} 条 (索引 {start_idx}~{end_idx-1})"
    )

    # ---- 统计信息 ----
    processed_count = 0
    skipped_count = 0
    error_count = 0
    total_inference_time = 0.0
    total_io_time = 0.0
    start_time = time.time()

    for key_idx, (key, data) in enumerate(
        tqdm(data_items, desc=f"[Part {part}] Processing", total=len(data_items))
    ):
        save_folder = os.path.join(output_image_folder, key)
        os.makedirs(save_folder, exist_ok=True)

        # 跳过已完成的
        existing_pngs = [f for f in os.listdir(save_folder) if f.endswith(".png")]
        if len(existing_pngs) > max_image_num + 1:
            skipped_count += 1
            continue

        main_image_save_path = os.path.join(save_folder, "main_image.png")

        metadata = data["metadata"]
        tag_json_data = data["word_tags"]
        annotation_data = data["annotation"]

        crop = metadata["crop"]
        bbox_data = annotation_data["ann_frame_data"]["annotations"]
        frame_idx = annotation_data["ann_frame_data"]["ann_frame_idx"]
        video_path = os.path.join(input_video_root, metadata["path"])

        # ---- 读取视频帧，保持 PIL Image 在内存中 ----
        io_start = time.time()
        try:
            vr = VideoReader(video_path)
            frame = vr[int(frame_idx)]
            s_x, e_x, s_y, e_y = crop
            input_image_np = frame.asnumpy()[s_y:e_y, s_x:e_x]
            # 保存原始图像到磁盘（后续流程可能需要）
            pil_main_image = Image.fromarray(input_image_np)
            pil_main_image.save(main_image_save_path)
            del vr  # 释放 VideoReader，但不做 gc.collect
        except Exception as e:
            print(f"{e} load video {video_path} error")
            error_count += 1
            continue
        total_io_time += time.time() - io_start

        # ---- 筛选高质量 tags ----
        valid_classes = set(
            tag_json_data["background"]
            + tag_json_data["subject"]
            + tag_json_data["object"]
        )

        ori_width = input_image_np.shape[1]
        ori_height = input_image_np.shape[0]
        original_area = ori_height * ori_width
        del input_image_np  # 不再需要 numpy 数组

        high_quality_tags = []
        for temp_bbox_data in bbox_data:
            x1, y1, x2, y2 = temp_bbox_data["bbox"]
            bbox_area = (x2 - x1) * (y2 - y1)
            area_ratio = bbox_area / original_area

            if area_ratio > 0.08 and temp_bbox_data["class_name"] in valid_classes:
                high_quality_tags.append(temp_bbox_data["class_name"])

        high_quality_tags = list(
            set(
                re.sub(r"\s*-\s*", "-", tag.strip()).replace(" ", "_")
                for tag in high_quality_tags
            )
        )
        random.shuffle(high_quality_tags)

        max_tags = min(random.randint(1, max_image_num), len(high_quality_tags))
        selected_tags = high_quality_tags[:max_tags]

        if not selected_tags:
            continue

        # ---- 构建所有 prompt，一次性批量推理 ----
        prompts = []
        tag_names = []
        for tag in selected_tags:
            prompt = (
                f"Extract the {tag} as a separate image based on the elements "
                f"in this picture, realistic-style, only one element."
            )
            prompts.append(prompt)
            tag_names.append(tag)

        # 批量推理：直接传内存中的 PIL Image，避免重复磁盘读取
        infer_start = time.time()
        try:
            result_images = generate_images_batch(
                pipeline=pipeline,
                prompts=prompts,
                input_image=pil_main_image,  # 内存中复用，不再每次从磁盘读
                num_inference_steps=args.num_inference_steps,
            )
        except Exception as e:
            print(f"批量推理 key '{key}' 时出错: {e}")
            error_count += 1
            continue
        total_inference_time += time.time() - infer_start

        # ---- 保存结果 ----
        io_start = time.time()
        for idx, (tag_name, result_img) in enumerate(zip(tag_names, result_images)):
            save_path = os.path.join(save_folder, f"{idx}_{tag_name}.png")
            try:
                result_img.save(save_path)
            except Exception as e:
                print(f"保存 '{save_path}' 时出错: {e}")
        total_io_time += time.time() - io_start

        processed_count += 1

        # ---- 定期 GC（每 gc_interval 个 key 一次，避免频繁 GC 带来的 CPU 开销）----
        if (key_idx + 1) % args.gc_interval == 0:
            gc.collect()
            torch.cuda.empty_cache()

        # ---- 定期打印统计信息 ----
        if (key_idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            avg_per_key = elapsed / (key_idx + 1)
            remaining = avg_per_key * (len(data_items) - key_idx - 1)
            print(
                f"\n[Part {part}] 进度: {key_idx + 1}/{len(data_items)} | "
                f"已处理: {processed_count} | 跳过: {skipped_count} | 错误: {error_count} | "
                f"推理耗时: {total_inference_time:.1f}s | IO耗时: {total_io_time:.1f}s | "
                f"平均: {avg_per_key:.2f}s/key | "
                f"预计剩余: {remaining/3600:.1f}h"
            )

    # ---- 最终统计 ----
    total_elapsed = time.time() - start_time
    print(
        f"\n{'='*60}\n"
        f"[Part {part}] 执行完毕\n"
        f"总耗时: {total_elapsed/3600:.2f}h\n"
        f"已处理: {processed_count} | 跳过: {skipped_count} | 错误: {error_count}\n"
        f"推理总耗时: {total_inference_time:.1f}s ({total_inference_time/total_elapsed*100:.1f}%)\n"
        f"IO总耗时: {total_io_time:.1f}s ({total_io_time/total_elapsed*100:.1f}%)\n"
        f"{'='*60}"
    )


if __name__ == "__main__":
    main()

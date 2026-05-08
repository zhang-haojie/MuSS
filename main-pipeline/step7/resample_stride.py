"""
从已完成推理的 multishot 结果（stride=1）中，按不同 stride 重采样窗口，
输出新的 JSONL 文件，无需重新推理。

原理：
  原脚本以 stride=1 生成了所有可能的滑窗（超集），
  本脚本根据原始输入 JSONL 重建分组和滑窗逻辑，
  用新的 stride 确定需要保留的窗口，
  然后从已有推理结果中精确匹配并输出。

用法示例：
  python step7/resample_stride.py \
      --data_root /path/to/crop_split \
      --input_jsonl /path/to/meta_caption_train.jsonl \
      --result_jsonl /path/to/meta_caption_multishot.jsonl \
      --out_jsonl /path/to/meta_caption_multishot_stride2.jsonl \
      --window_frame_count 160 \
      --new_stride 2
"""

import argparse
import json
import os
import re
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser("从已有 multishot 推理结果中按新 stride 重采样")

    parser.add_argument("--data_root", type=str, required=True,
                        help="视频数据根目录（与原脚本一致）")
    parser.add_argument("--input_jsonl", type=str, required=True,
                        help="原始输入 JSONL（与推理时使用的相同）")
    parser.add_argument("--result_jsonl", type=str, required=True,
                        help="已有的 multishot 推理结果 JSONL（stride=1 的完整结果）")
    parser.add_argument("--out_jsonl", type=str, required=True,
                        help="输出的新 stride 结果 JSONL 路径")

    parser.add_argument("--window_frame_count", type=int, default=160,
                        help="每个窗口的目标帧数（与推理时一致）")
    parser.add_argument("--new_stride", type=int, required=True,
                        help="新的 stride 值（必须 >= 1）")

    return parser.parse_args()


def group_jsonl_by_folder(jsonl_path, data_root):
    """与原脚本完全一致的分组逻辑"""
    groups = defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            item = json.loads(line)

            raw_path = item.get("file_path", item.get("video_path"))
            raw_text = item.get("text", item.get("caption"))

            if os.path.isabs(raw_path):
                video_path = raw_path
            else:
                video_path = os.path.join(data_root, raw_path)

            item["video_path"] = video_path
            item["caption"] = raw_text

            folder = os.path.dirname(video_path)
            groups[folder].append(item)

    for k in groups:
        def extract_number_from_path(path):
            filename = os.path.basename(path)
            match = re.search(r'(\d+)(?:\.(mp4|avi|mov|mkv))?$', filename)
            if match:
                return int(match.group(1))
            return 999999

        groups[k].sort(key=lambda x: extract_number_from_path(x["video_path"]))

    return groups


def build_windows(groups, window_frame_count, stride):
    """
    与原脚本完全一致的滑窗构建逻辑，
    返回每个窗口的 video_path 元组列表。
    """
    windows = []

    for group_key, items in groups.items():
        shots_len = len(items)
        starts = range(0, shots_len, stride)

        for start in starts:
            cur_group = []
            cur_frame_sum = 0

            for i in range(start, shots_len):
                shot = items[i].copy()
                clip_frames = shot.get("frame_count", 0)
                frames_needed = window_frame_count - cur_frame_sum

                if len(cur_group) >= 10:
                    break

                if clip_frames <= frames_needed:
                    cur_group.append(shot)
                    cur_frame_sum += clip_frames
                else:
                    if frames_needed < 32:
                        break
                    cur_group.append(shot)
                    cur_frame_sum += frames_needed
                    break

            if cur_group:
                if len(cur_group) > 1:
                    key = tuple(item["video_path"] for item in cur_group)
                    windows.append(key)

                if cur_group[-1]["video_path"] == items[-1]["video_path"]:
                    break

    return windows


def load_result_index(result_jsonl_path):
    """
    加载已有推理结果，以 video_path_list 元组为 key 建立索引。
    """
    index = {}
    with open(result_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            item = json.loads(line)
            key = tuple(item["video_path_list"])
            index[key] = item
    return index


def main():
    args = parse_args()

    print(f"[1/4] 读取原始输入 JSONL 并分组...")
    groups = group_jsonl_by_folder(args.input_jsonl, args.data_root)
    print(f"  共 {len(groups)} 个分组")

    print(f"[2/4] 以 new_stride={args.new_stride} 重建滑窗...")
    new_windows = build_windows(groups, args.window_frame_count, args.new_stride)
    new_window_set = set(new_windows)
    print(f"  新 stride 下共 {len(new_windows)} 个窗口（去重后 {len(new_window_set)} 个）")

    print(f"[3/4] 加载已有推理结果索引...")
    result_index = load_result_index(args.result_jsonl)
    print(f"  已有推理结果共 {len(result_index)} 条")

    print(f"[4/4] 匹配并输出...")
    matched = 0
    missing = 0

    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        # 保持与 new_windows 的顺序一致
        seen = set()
        for window_key in new_windows:
            if window_key in seen:
                continue
            seen.add(window_key)

            if window_key in result_index:
                f.write(json.dumps(result_index[window_key], ensure_ascii=False) + "\n")
                matched += 1
            else:
                missing += 1
                if missing <= 10:
                    # 只打印前几个未命中的，避免刷屏
                    print(f"  [未命中] {list(window_key)[:2]}... (共{len(window_key)}个shot)")

    print(f"\n完成！")
    print(f"  匹配成功: {matched}")
    print(f"  未命中:   {missing}")
    if missing > 0:
        print(f"  提示: 未命中的窗口可能是原始推理（stride=1）时因输出条数不匹配被跳过的。")
    print(f"  输出文件: {args.out_jsonl}")


if __name__ == "__main__":
    main()

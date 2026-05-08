import pandas as pd
import os
import sys
import json

from utils.filter import filter
from utils.logger import logger


def main():
    # ================= 配置区域 (使用你提供的完整路径) =================
    
    # 原始元数据文件
    META_FILE_PATH = "/path/to/muss/Videos/videos_clips/meta_file_info.jsonl"
    
    # 各项指标的标注文件路径
    SEMANTIC_CONSISTENCY_SAVED_PATH = "/path/to/muss/Videos/videos_clips/meta_consistency_info.jsonl"
    QUALITY_SAVED_PATH = "/path/to/muss/Videos/videos_clips/meta_quality_info_siglip.jsonl"
    TEXT_SAVED_PATH = "/path/to/muss/Videos/videos_clips/meta_text_info.jsonl"
    MOTION_SAVED_PATH = "/path/to/muss/Videos/videos_clips/meta_motion_info.jsonl"

    # 阈值设置
    MIN_SEMANTIC_CONSISTENCY_SCORE = 0.8
    MIN_AESTHETIC_SCORE_SIGLIP = 3.0
    MIN_TEXT_SCORE = 0.02
    MIN_MOTION_SCORE = 0.0
    MAX_MOTION_SCORE = 20.0
    
    # 输出文件路径 (保存在同一目录下)
    OUTPUT_FILE_PATH = os.path.join(os.path.dirname(META_FILE_PATH), "meta_file_info_filtered.jsonl")

    # ===================================================================

    print(f"正在读取主文件: {META_FILE_PATH}")
    if not os.path.exists(META_FILE_PATH):
        print(f"错误: 找不到文件 {META_FILE_PATH}")
        return

    # 1. 读取原始视频列表
    # 使用 pandas 读取 jsonl
    try:
        df_meta = pd.read_json(META_FILE_PATH, lines=True)
        # 获取视频路径列表
        video_path_list = df_meta["video_path"].tolist()
        print(f"原始视频总数: {len(video_path_list)}")
    except Exception as e:
        print(f"读取 meta_file_info.jsonl 失败: {e}")
        return

    # 2. 执行过滤
    print("开始过滤...")
    
    try:
        filtered_paths = filter(
            video_path_list=video_path_list,
            
            # 基础信息 (本次不涉及分辨率/时长过滤，设为None)
            basic_metadata_path=None, 
            
            # 美学分数 (SigLIP)
            aesthetic_score_siglip_metadata_path=QUALITY_SAVED_PATH,
            min_aesthetic_score_siglip=MIN_AESTHETIC_SCORE_SIGLIP,
            
            # 文本分数 (过滤掉包含文字过多的视频)
            text_score_metadata_path=TEXT_SAVED_PATH,
            min_text_score=MIN_TEXT_SCORE,
            
            # 运动分数
            motion_score_metadata_path=MOTION_SAVED_PATH,
            min_motion_score=MIN_MOTION_SCORE,
            max_motion_score=MAX_MOTION_SCORE,
            
            # 语义一致性 (注意：filter.py 要求这里是 list[str])
            semantic_consistency_score_metadata_path=[SEMANTIC_CONSISTENCY_SAVED_PATH],
            min_semantic_consistency_score=MIN_SEMANTIC_CONSISTENCY_SCORE,
            
            # 指定列名
            video_path_column="video_path"
        )
    except Exception as e:
        print(f"过滤过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return

    # 3. 保存结果
    remaining_count = len(filtered_paths)
    removed_count = len(video_path_list) - remaining_count
    
    print("-" * 30)
    print(f"过滤完成。")
    print(f"保留视频: {remaining_count}")
    print(f"移除视频: {removed_count}")
    
    if remaining_count > 0:
        print(f"正在保存结果到: {OUTPUT_FILE_PATH}")
        # 筛选原始 DataFrame
        df_filtered = df_meta[df_meta["video_path"].isin(filtered_paths)]
        
        # 保存为 jsonl
        df_filtered.to_json(OUTPUT_FILE_PATH, orient="records", lines=True, force_ascii=False)
        print(f"保存成功: {OUTPUT_FILE_PATH}")
        
        # 验证一下保存的行数
        print(f"验证: 输出文件包含 {len(df_filtered)} 行")
    else:
        print("警告: 过滤后没有剩余视频，未保存文件。")

if __name__ == "__main__":
    main()
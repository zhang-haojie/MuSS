"""Compute a CLIP-based visual-concept describability score.

This script complements the OCR-based ``compute_text_score.py``. The paper's
"Text-Visual Alignment Baseline" removes shots that lack meaningful visual
concepts; here we approximate that with the maximum CLIP similarity between
sampled video frames and a small bank of generic cinematic prompts.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from natsort import natsorted
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor
from typing import Optional

from utils.filter import filter
from utils.video_utils import extract_frames


DEFAULT_PROMPTS = [
    "a cinematic shot of a person",
    "a cinematic shot of people interacting",
    "a cinematic shot of an indoor scene",
    "a cinematic shot of an outdoor scene",
    "a close-up cinematic shot",
    "a wide establishing cinematic shot",
    "a moving subject in a film scene",
    "objects and environment in a film scene",
]


def load_prompts(path: Optional[str]) -> list[str]:
    if not path:
        return DEFAULT_PROMPTS
    with open(path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts or DEFAULT_PROMPTS


@torch.no_grad()
def score_video(video_path, processor, model, prompts, device, sample_method, num_sampled_frames):
    _, frames = extract_frames(
        video_path,
        sample_method=sample_method,
        num_sampled_frames=num_sampled_frames,
    )
    if not frames:
        return 0.0, []
    frames = [frame if isinstance(frame, Image.Image) else Image.fromarray(frame) for frame in frames]
    image_inputs = processor(images=frames, return_tensors="pt").to(device)
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    image_features = model.get_image_features(**image_inputs)
    text_features = model.get_text_features(**text_inputs)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    scores = image_features @ text_features.T
    frame_scores = scores.max(dim=1).values.detach().cpu().numpy().tolist()
    return float(np.mean(frame_scores)), [float(v) for v in frame_scores]


def parse_args():
    parser = argparse.ArgumentParser(description="Compute CLIP visual-concept describability scores.")
    parser.add_argument("--video_metadata_path", type=str, required=True)
    parser.add_argument("--video_folder", type=str, default="")
    parser.add_argument("--video_path_column", type=str, default="video_path")
    parser.add_argument("--model_path", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--prompt_bank", type=str, default=None)
    parser.add_argument("--frame_sample_method", type=str, default="uniform")
    parser.add_argument("--num_sampled_frames", type=int, default=4)
    parser.add_argument("--saved_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--basic_metadata_path", type=str, default=None)
    parser.add_argument("--min_resolution", type=float, default=0)
    parser.add_argument("--min_duration", type=float, default=-1)
    parser.add_argument("--max_duration", type=float, default=-1)
    parser.add_argument("--aesthetic_score_siglip_metadata_path", type=str, default=None)
    parser.add_argument("--min_aesthetic_score_siglip", type=float, default=4.0)
    parser.add_argument("--semantic_consistency_score_metadata_path", nargs="+", type=str, default=None)
    parser.add_argument("--min_semantic_consistency_score", type=float, default=0.80)
    return parser.parse_args()


def _save(rows, path):
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_json(path, lines=True) if path.endswith(".jsonl") else pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    if path.endswith(".jsonl"):
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    elif path.endswith(".csv"):
        df.to_csv(path, index=False)
    else:
        raise ValueError("--saved_path must end with .jsonl or .csv")


def main():
    args = parse_args()
    df = pd.read_json(args.video_metadata_path, lines=True) if args.video_metadata_path.endswith(".jsonl") else pd.read_csv(args.video_metadata_path)
    video_paths = df[args.video_path_column].tolist()
    video_paths = filter(
        video_paths,
        basic_metadata_path=args.basic_metadata_path,
        min_resolution=args.min_resolution,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        aesthetic_score_siglip_metadata_path=args.aesthetic_score_siglip_metadata_path,
        min_aesthetic_score_siglip=args.min_aesthetic_score_siglip,
        semantic_consistency_score_metadata_path=args.semantic_consistency_score_metadata_path,
        min_semantic_consistency_score=args.min_semantic_consistency_score,
        video_path_column=args.video_path_column,
    )
    video_paths = natsorted(video_paths)

    processed = set()
    if os.path.exists(args.saved_path):
        old = pd.read_json(args.saved_path, lines=True) if args.saved_path.endswith(".jsonl") else pd.read_csv(args.saved_path)
        processed = set(old[args.video_path_column].tolist())

    prompts = load_prompts(args.prompt_bank)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModel.from_pretrained(args.model_path).to(args.device).eval()

    rows = []
    for rel_path in tqdm(video_paths, desc="Computing visual concept score"):
        if rel_path in processed:
            continue
        video_path = os.path.join(args.video_folder, rel_path) if args.video_folder else rel_path
        try:
            mean_score, frame_scores = score_video(
                video_path,
                processor,
                model,
                prompts,
                args.device,
                args.frame_sample_method,
                args.num_sampled_frames,
            )
            rows.append({
                args.video_path_column: rel_path,
                "visual_concept_score": round(mean_score, 6),
                "frame_visual_concept_scores": frame_scores,
            })
        except Exception as exc:
            rows.append({
                args.video_path_column: rel_path,
                "visual_concept_score": -1.0,
                "error": str(exc),
            })
        if len(rows) >= 50:
            _save(rows, args.saved_path)
            rows = []
    if rows:
        _save(rows, args.saved_path)


if __name__ == "__main__":
    main()

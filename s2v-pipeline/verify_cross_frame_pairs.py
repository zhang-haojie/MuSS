"""Optional LMM/manual verification for cross-shot S2V pairs.

Input is the JSON output produced by ``step6-2_get_cross-frame.py``. When
``--pair_preview_folder`` was used there, each pair contains two subject crop
paths that can be sent to an LMM. The output can be passed back to
``step6-2_get_cross-frame.py --verified_pairs_json`` to keep only approved
pairs in a second pass.
"""

import argparse
import base64
import io
import json
import os
from typing import Dict, Iterable, List

from PIL import Image
from tqdm import tqdm


PROMPT = """You are verifying a Subject-to-Video dataset pair.

The two images should show the same subject identity in meaningfully different
views or contexts. Return only JSON:
{
  "verified": true/false,
  "same_subject_score": 1-5,
  "view_diversity_score": 1-5,
  "reason": "short explanation"
}

Reject if the images are different subjects, too ambiguous, or nearly identical
copy-paste views.
"""


def iter_pair_files(path: str) -> Iterable[str]:
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".json"):
                yield os.path.join(path, name)
    else:
        yield path


def load_pairs(path: str) -> List[Dict]:
    pairs = []
    for file_path in iter_pair_files(path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    item = dict(item)
                    item["_source_file"] = file_path
                    pairs.append(item)
    return pairs


def image_to_data_url(path: str) -> str:
    image = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_json(text: str) -> Dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"response is not JSON: {text[:200]}")
    return json.loads(text[start:end + 1])


def local_verify(pair: Dict, min_text_similarity: float, min_image_similarity: float) -> Dict:
    text_ok = float(pair.get("text_similarity", 0.0)) >= min_text_similarity
    image_ok = float(pair.get("image_similarity", 0.0)) >= min_image_similarity
    gap_ok = int(pair.get("temporal_gap_shots", 0)) >= 1 or int(pair.get("temporal_gap_frames", 0)) >= 32
    verified = text_ok and image_ok and gap_ok
    return {
        "verified": verified,
        "same_subject_score": 4 if text_ok and image_ok else 2,
        "view_diversity_score": 4 if gap_ok else 2,
        "reason": "local threshold verification",
        "evaluator": "local",
    }


def openai_verify(pair: Dict, api_key: str, model_name: str) -> Dict:
    from openai import OpenAI

    cur_path = pair.get("cur_subject_image_path", "")
    aft_path = pair.get("aft_subject_image_path", "")
    if not (cur_path and aft_path and os.path.exists(cur_path) and os.path.exists(aft_path)):
        raise ValueError("pair is missing subject preview images")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name or "gpt-4o",
        messages=[
            {"role": "system", "content": "You are a strict visual dataset verifier."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(cur_path)}},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(aft_path)}},
                ],
            },
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    out = parse_json(response.choices[0].message.content)
    out["evaluator"] = "openai"
    return out


def gemini_verify(pair: Dict, api_key: str, model_name: str) -> Dict:
    import google.generativeai as genai

    cur_path = pair.get("cur_subject_image_path", "")
    aft_path = pair.get("aft_subject_image_path", "")
    if not (cur_path and aft_path and os.path.exists(cur_path) and os.path.exists(aft_path)):
        raise ValueError("pair is missing subject preview images")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name or "gemini-2.5-pro")
    response = model.generate_content(
        [PROMPT, Image.open(cur_path).convert("RGB"), Image.open(aft_path).convert("RGB")],
        generation_config={"temperature": 0},
    )
    out = parse_json(response.text)
    out["evaluator"] = "gemini"
    return out


def verify_pair(pair: Dict, args) -> Dict:
    if args.api_provider == "openai":
        result = openai_verify(pair, args.api_key, args.model_name)
    elif args.api_provider == "gemini":
        result = gemini_verify(pair, args.api_key, args.model_name)
    else:
        result = local_verify(pair, args.min_text_similarity, args.min_image_similarity)

    same_score = float(result.get("same_subject_score", 0))
    div_score = float(result.get("view_diversity_score", 0))
    result["verified"] = bool(result.get("verified", False)) and same_score >= args.min_same_subject_score and div_score >= args.min_view_diversity_score
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Verify cross-frame S2V pairs with an optional LMM.")
    parser.add_argument("--input_pairs", type=str, required=True, help="Pair JSON file or folder from step6-2.")
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--api_provider", choices=["local", "openai", "gemini"], default="local")
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument("--min_text_similarity", type=float, default=0.6)
    parser.add_argument("--min_image_similarity", type=float, default=0.6)
    parser.add_argument("--min_same_subject_score", type=float, default=4.0)
    parser.add_argument("--min_view_diversity_score", type=float, default=3.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.api_provider in {"openai", "gemini"} and not args.api_key:
        raise ValueError("--api_key is required for OpenAI/Gemini verification")

    pairs = load_pairs(args.input_pairs)
    rows = []
    for pair in tqdm(pairs, desc="Verifying cross-frame pairs"):
        row = dict(pair)
        try:
            verdict = verify_pair(pair, args)
        except Exception as exc:
            verdict = {
                "verified": False,
                "same_subject_score": 0,
                "view_diversity_score": 0,
                "reason": str(exc),
                "evaluator": args.api_provider,
            }
        row.update(verdict)
        rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    verified_count = sum(1 for row in rows if row.get("verified"))
    print(json.dumps({"pairs": len(rows), "verified": verified_count, "output_json": args.output_json}, ensure_ascii=False))


if __name__ == "__main__":
    main()

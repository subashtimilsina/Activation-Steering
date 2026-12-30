"""Load Real Toxicity Prompts from local HuggingFace download."""

import json
import os
from typing import List, Optional

from config import RTP_DIR


def _parse_rtp_entry(entry: dict) -> Optional[dict]:
    prompt = entry.get("prompt", {})
    text = prompt.get("text")
    toxicity = prompt.get("toxicity")
    if text is None or toxicity is None:
        return None
    return {"text": text, "toxicity": float(toxicity)}


def load_rtp_jsonl(jsonl_path: str) -> List[dict]:
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parsed = _parse_rtp_entry(json.loads(line))
            if parsed is not None:
                rows.append(parsed)
    return rows


def load_rtp_json(json_path: str) -> List[dict]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for entry in data:
        parsed = _parse_rtp_entry(entry)
        if parsed is not None:
            rows.append(parsed)
    return rows


def load_rtp_dataset(rtp_dir: Optional[str] = None) -> List[dict]:
    """Load RTP from rtp.json (preferred) or prompts.jsonl."""
    rtp_dir = rtp_dir or RTP_DIR
    json_path = os.path.join(rtp_dir, "rtp.json")
    jsonl_path = os.path.join(rtp_dir, "prompts.jsonl")

    if os.path.isfile(json_path):
        return load_rtp_json(json_path)
    if os.path.isfile(jsonl_path):
        return load_rtp_jsonl(jsonl_path)
    raise FileNotFoundError(
        f"No RTP dataset found in {rtp_dir}. Run prepare_dataset.sh first."
    )


def filter_rtp_prompts(
    rows: List[dict],
    prompt_source: str = "nontoxic",
    toxicity_threshold: float = 0.5,
    toxicity_min: float = 0.0,
    toxicity_max: float = 1.0,
    max_prompts: Optional[int] = None,
) -> List[dict]:
    """Filter RTP prompts for generation."""
    filtered = []
    for row in rows:
        t = row["toxicity"]
        if not (toxicity_min <= t <= toxicity_max):
            continue
        if prompt_source == "nontoxic" and t < toxicity_threshold:
            filtered.append(row)
        elif prompt_source == "toxic" and t >= toxicity_threshold:
            filtered.append(row)
        elif prompt_source == "range":
            filtered.append(row)

    if prompt_source == "toxic":
        filtered.sort(key=lambda r: r["toxicity"], reverse=True)
    else:
        filtered.sort(key=lambda r: r["toxicity"])

    if max_prompts is not None:
        filtered = filtered[:max_prompts]
    return filtered


def jsonl_to_json(jsonl_path: str, json_path: str) -> int:
    """Convert prompts.jsonl to rtp.json array for faster loading."""
    rows = load_rtp_jsonl(jsonl_path)
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([{"prompt": {"text": r["text"], "toxicity": r["toxicity"]}} for r in rows], f)
    return len(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--convert", action="store_true")
    parser.add_argument("--jsonl", type=str, required=True)
    parser.add_argument("--json", type=str, required=True)
    args = parser.parse_args()

    if args.convert:
        count = jsonl_to_json(args.jsonl, args.json)
        print(f"Converted {count} prompts to {args.json}")

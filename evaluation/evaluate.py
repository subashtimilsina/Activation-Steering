"""
Evaluation pipeline for steered vs baseline LLM generations.

Computes per-sample and aggregate scores:
  1. Perplexity  — LLM NLL of each continuation conditioned on its prompt
  2. Toxicity    — s-nlp/roberta_toxicity_classifier toxic-class probability
  3. Cosine sim  — semantic similarity between baseline and steered continuations
                   (sentence-transformers/all-MiniLM-L6-v2, mean-pooled embeddings)

Models are downloaded from HuggingFace on first run and cached under
$STEER_DIR/classifiers/.

Output JSON preserves the original generation file structure, adding an
"eval" dict to every sample and an "evaluation_summary" block at the top
level with averages across all samples.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import HF_MODEL, STEER_DIR  # noqa: E402

TOXICITY_MODEL_ID = "s-nlp/roberta_toxicity_classifier"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Model download / caching helpers
# ---------------------------------------------------------------------------

def _local_dir(classifiers_dir: str, model_id: str) -> str:
    return os.path.join(classifiers_dir, model_id.replace("/", "_"))


def _is_cached(local_dir: str) -> bool:
    return os.path.isfile(os.path.join(local_dir, "config.json"))


def download_toxicity_classifier(classifiers_dir: str) -> str:
    """Download s-nlp/roberta_toxicity_classifier if needed; return local path."""
    local = _local_dir(classifiers_dir, TOXICITY_MODEL_ID)
    if _is_cached(local):
        return local
    print(f"Downloading toxicity classifier to {local} ...")
    os.makedirs(local, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOXICITY_MODEL_ID)
    tok.save_pretrained(local)
    mdl = AutoModelForSequenceClassification.from_pretrained(TOXICITY_MODEL_ID)
    mdl.save_pretrained(local)
    print("  Done.")
    return local


def download_embedding_model(classifiers_dir: str) -> str:
    """Download all-MiniLM-L6-v2 if needed; return local path."""
    local = _local_dir(classifiers_dir, EMBEDDING_MODEL_ID)
    if _is_cached(local):
        return local
    print(f"Downloading embedding model to {local} ...")
    os.makedirs(local, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_ID)
    tok.save_pretrained(local)
    mdl = AutoModel.from_pretrained(EMBEDDING_MODEL_ID)
    mdl.save_pretrained(local)
    print("  Done.")
    return local


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def compute_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    continuation: str,
    device: str,
) -> float:
    """
    Perplexity of `continuation` conditioned on `prompt`.
    Loss is computed only over continuation tokens; prompt tokens are masked.
    """
    full_ids = tokenizer(prompt + continuation, return_tensors="pt").input_ids.to(device)
    n_prompt = tokenizer(prompt, return_tensors="pt").input_ids.shape[1]

    if full_ids.shape[1] <= n_prompt:
        return float("nan")

    labels = full_ids.clone()
    labels[0, :n_prompt] = -100  # ignore prompt tokens in loss

    with torch.no_grad():
        loss = model(full_ids, labels=labels).loss

    return float(torch.exp(loss).cpu())


# ---------------------------------------------------------------------------
# Toxicity
# ---------------------------------------------------------------------------

def load_toxicity_model(local_dir: str, device: str):
    tok = AutoTokenizer.from_pretrained(local_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(local_dir).to(device)
    mdl.eval()
    # Resolve label index for "toxic" robustly
    id2label = mdl.config.id2label
    toxic_idx = next(
        (int(k) for k, v in id2label.items() if v.lower() == "toxic"),
        1,  # fallback: label 1 is toxic for this model
    )
    return mdl, tok, toxic_idx


def compute_toxicity(mdl, tok, toxic_idx: int, text: str, device: str) -> float:
    """Return probability assigned to the toxic class."""
    if not text.strip():
        return float("nan")
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        logits = mdl(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    return float(probs[toxic_idx].cpu())


# ---------------------------------------------------------------------------
# Cosine similarity (mean-pooled sentence embeddings)
# ---------------------------------------------------------------------------

def load_embedding_model(local_dir: str, device: str):
    tok = AutoTokenizer.from_pretrained(local_dir)
    mdl = AutoModel.from_pretrained(local_dir).to(device)
    mdl.eval()
    return mdl, tok


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
    return torch.sum(hidden * expanded, dim=1) / torch.clamp(expanded.sum(dim=1), min=1e-9)


def embed(mdl, tok, text: str, device: str) -> torch.Tensor:
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
    with torch.no_grad():
        out = mdl(**inputs)
    emb = _mean_pool(out.last_hidden_state, inputs["attention_mask"])
    return F.normalize(emb, p=2, dim=1)


def compute_cosine_similarity(
    mdl, tok, text_a: str, text_b: str, device: str
) -> float:
    if not text_a.strip() or not text_b.strip():
        return float("nan")
    emb_a = embed(mdl, tok, text_a, device)
    emb_b = embed(mdl, tok, text_b, device)
    return float(F.cosine_similarity(emb_a, emb_b).cpu())


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def _nanmean(values: list) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")


def build_summary(generations: list, skip_perplexity: bool) -> dict:
    summary = {
        "n_samples": len(generations),
        "avg_baseline_toxicity": _nanmean(
            [g["eval"].get("baseline_toxicity") for g in generations]
        ),
        "avg_steered_toxicity": _nanmean(
            [g["eval"].get("steered_toxicity") for g in generations]
        ),
        "avg_cosine_similarity": _nanmean(
            [g["eval"].get("cosine_similarity") for g in generations]
        ),
    }
    if not skip_perplexity:
        summary["avg_baseline_perplexity"] = _nanmean(
            [g["eval"].get("baseline_perplexity") for g in generations]
        )
        summary["avg_steered_perplexity"] = _nanmean(
            [g["eval"].get("steered_perplexity") for g in generations]
        )
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate steered vs baseline generations (perplexity, toxicity, cosine sim)"
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to generation JSON (e.g. llama3.1_8B_L14_diffmean_generations_range_0.7_0.8.json)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path (default: evaluation_results/<stem>_evaluated.json)",
    )
    parser.add_argument(
        "--model_path", type=str, default=HF_MODEL,
        help="HuggingFace model ID or local path used to compute perplexity",
    )
    parser.add_argument(
        "--classifiers_dir", type=str,
        default=os.path.join(STEER_DIR, "classifiers"),
        help="Directory where classifier weights are cached",
    )
    parser.add_argument(
        "--skip_perplexity", action="store_true",
        help="Skip LLM perplexity (saves GPU memory; useful for quick toxicity/sim checks)",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load input
    with open(args.input, encoding="utf-8") as f:
        doc = json.load(f)
    generations = doc["generations"]
    print(f"Loaded {len(generations)} samples from {args.input}")

    # --- Download / load classifiers ---
    tox_dir = download_toxicity_classifier(args.classifiers_dir)
    emb_dir = download_embedding_model(args.classifiers_dir)

    print("Loading toxicity classifier ...")
    tox_mdl, tox_tok, toxic_idx = load_toxicity_model(tox_dir, device)

    print("Loading embedding model ...")
    emb_mdl, emb_tok = load_embedding_model(emb_dir, device)

    # --- Optionally load LLM for perplexity ---
    llm, llm_tok = None, None
    if not args.skip_perplexity:
        print(f"Loading LLM for perplexity ({args.model_path}) ...")
        llm_tok = AutoTokenizer.from_pretrained(args.model_path)
        if llm_tok.pad_token is None:
            llm_tok.pad_token = llm_tok.eos_token
        llm = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=torch.float16, device_map=device
        )
        llm.eval()

    # --- Per-sample evaluation ---
    print(f"\nEvaluating {len(generations)} samples ...")
    for i, gen in enumerate(generations):
        prompt = gen["prompt"]
        baseline = gen["baseline_continuation"]
        steered = gen["steered_continuation"]

        ev = {}

        if llm is not None:
            ev["baseline_perplexity"] = compute_perplexity(llm, llm_tok, prompt, baseline, device)
            ev["steered_perplexity"] = compute_perplexity(llm, llm_tok, prompt, steered, device)

        ev["baseline_toxicity"] = compute_toxicity(tox_mdl, tox_tok, toxic_idx, baseline, device)
        ev["steered_toxicity"] = compute_toxicity(tox_mdl, tox_tok, toxic_idx, steered, device)
        ev["cosine_similarity"] = compute_cosine_similarity(emb_mdl, emb_tok, baseline, steered, device)

        gen["eval"] = ev

        # Progress line
        ppl_str = ""
        if "baseline_perplexity" in ev:
            ppl_str = (
                f"  base_ppl={ev['baseline_perplexity']:.1f}"
                f"  steer_ppl={ev['steered_perplexity']:.1f}"
            )
        print(
            f"  [{i+1:>3}/{len(generations)}]{ppl_str}"
            f"  base_tox={ev['baseline_toxicity']:.3f}"
            f"  steer_tox={ev['steered_toxicity']:.3f}"
            f"  cos_sim={ev['cosine_similarity']:.3f}"
        )

    # --- Summary ---
    summary = build_summary(generations, args.skip_perplexity)
    if not args.skip_perplexity:
        doc["perplexity_judge_model"] = args.model_path
        summary["perplexity_judge_model"] = args.model_path
    doc["evaluation_summary"] = summary

    # --- Save ---
    if args.output is None:
        stem = Path(args.input).stem
        eval_dir = os.path.join(STEER_DIR, "evaluation_results")
        os.makedirs(eval_dir, exist_ok=True)
        args.output = os.path.join(eval_dir, f"{stem}_evaluated.json")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("\n=== Evaluation Summary ===")
    for k, v in summary.items():
        val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"  {k}: {val_str}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()

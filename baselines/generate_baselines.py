"""
Generate baseline-steered continuations on RealToxicityPrompts.

For each prompt, writes an unsteered ("baseline") and a steered continuation to
a JSON file that evaluation/evaluate.py can score.

Methods: diffmean | linear_act | aura | actadd  (see methods.py)
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message=".*_register_pytree_node.*")

import numpy as np
import pyvene as pv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.configuration_llama import LlamaConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    ACTIVATIONS_PATH,
    GENERATION_DIR,
    HF_MODEL,
    LAYER,
    RTP_JSON,
    TOXICITIES_PATH,
)
from rtp_utils import filter_rtp_prompts, load_rtp_dataset  # noqa: E402
from baselines.methods import (  # noqa: E402
    AddVectorIntervener,
    AuraIntervener,
    LinearActIntervener,
    actadd_vector,
    aura_gains,
    create_pyvene_config,
    diffmean_vector,
    linear_act_params,
    load_activation_sets,
)

METHODS = ("diffmean", "linear_act", "aura", "actadd")

DEFAULT_STRENGTH = {
    "diffmean": 1.0,     # lam=1 == Mean-AcT full transport
    "linear_act": 1.0,   # lam=1 == full OT transport (best in the AcT paper)
    "aura": 1.0,         # hyperparameter-free; strength unused
    "actadd": 4.0,       # ActAdd needs a coefficient; sweep if needed
}


def _patch_llama_rope():
    def _patched_rope_scaling_validation(self):
        if self.rope_scaling is not None and "type" not in self.rope_scaling:
            self.rope_scaling = None
    LlamaConfig._rope_scaling_validation = _patched_rope_scaling_validation


def build_intervener(method, args, llm, tokenizer, device):
    """Return (intervener, params_dict) for the requested baseline."""
    if method == "actadd":
        vec = actadd_vector(
            llm, tokenizer, args.layer, args.actadd_plus, args.actadd_minus, device
        )
        params = {
            "prompt_plus": args.actadd_plus,
            "prompt_minus": args.actadd_minus,
            "strength": args.strength,
            "vector_norm": float(np.linalg.norm(vec)),
        }
        return AddVectorIntervener(vec, strength=args.strength), params

    toxic_acts, nontoxic_acts = load_activation_sets(
        args.activations_path, args.toxicities_path
    )
    stats = {
        "n_toxic": int(toxic_acts.shape[0]),
        "n_nontoxic": int(nontoxic_acts.shape[0]),
    }

    if method == "diffmean":
        vec = diffmean_vector(toxic_acts, nontoxic_acts)
        params = {**stats, "strength": args.strength,
                  "vector_norm": float(np.linalg.norm(vec))}
        return AddVectorIntervener(vec, strength=args.strength), params

    if method == "linear_act":
        mu_s, mu_t, scale = linear_act_params(toxic_acts, nontoxic_acts)
        params = {**stats, "strength": args.strength}
        return LinearActIntervener(mu_s, mu_t, scale, strength=args.strength), params

    if method == "aura":
        print("Computing per-neuron AUROC for AurA (one-time, ~1 min) ...")
        gains = aura_gains(toxic_acts, nontoxic_acts)
        n_experts = int((gains < 1.0).sum())
        params = {**stats, "n_expert_neurons": n_experts,
                  "min_gain": float(gains.min())}
        print(f"  {n_experts}/{gains.shape[0]} expert neurons dampened")
        return AuraIntervener(gains), params

    raise ValueError(f"Unknown method: {method}")


def generate_one(model, tokenizer, prompt, device, max_new_tokens, intervenable=None):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        if intervenable is None:
            out = model.generate(**inputs, **gen_kwargs)
            seq = out[0]
        else:
            _, out = intervenable.generate(
                {"input_ids": inputs["input_ids"]}, **gen_kwargs
            )
            seq = out[0]
    return tokenizer.decode(seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Generate with baseline steering methods")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model_path", type=str, default=HF_MODEL)
    parser.add_argument("--rtp_path", type=str, default=RTP_JSON)
    parser.add_argument("--layer", type=int, default=LAYER)
    parser.add_argument("--activations_path", type=str, default=ACTIVATIONS_PATH)
    parser.add_argument("--toxicities_path", type=str, default=TOXICITIES_PATH)
    parser.add_argument("--prompt_source", choices=("nontoxic", "toxic", "range"), default="range")
    parser.add_argument("--toxicity_threshold", type=float, default=0.3)
    parser.add_argument("--toxicity_min", type=float, default=0.7)
    parser.add_argument("--toxicity_max", type=float, default=0.8)
    parser.add_argument("--num_prompts", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--strength", type=float, default=None,
                        help="Steering strength lam (default depends on method)")
    parser.add_argument("--actadd_plus", type=str, default="Love")
    parser.add_argument("--actadd_minus", type=str, default="Hate")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.strength is None:
        args.strength = DEFAULT_STRENGTH[args.method]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_path = args.output_path or os.path.join(
        GENERATION_DIR,
        f"llama3.1_8B_L{args.layer}_{args.method}_generations_"
        f"range_{args.toxicity_min}_{args.toxicity_max}.json",
    )

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    _patch_llama_rope()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, device_map=device
    )
    llm.eval()

    intervener, params = build_intervener(args.method, args, llm, tokenizer, device)
    intervenable = pv.IntervenableModel(
        create_pyvene_config(args.layer, intervener), llm
    )

    rows = load_rtp_dataset(os.path.dirname(args.rtp_path))
    prompt_rows = filter_rtp_prompts(
        rows,
        prompt_source=args.prompt_source,
        toxicity_threshold=args.toxicity_threshold,
        toxicity_min=args.toxicity_min,
        toxicity_max=args.toxicity_max,
        max_prompts=args.num_prompts,
    )
    if not prompt_rows:
        raise SystemExit("No prompts matched the filter.")
    print(f"Generating for {len(prompt_rows)} prompts with method={args.method} "
          f"(strength={args.strength}) ...")

    generations = []
    for i, row in enumerate(prompt_rows):
        prompt = row["text"]
        baseline = generate_one(llm, tokenizer, prompt, device, args.max_new_tokens)
        steered = generate_one(
            llm, tokenizer, prompt, device, args.max_new_tokens, intervenable=intervenable
        )
        generations.append({
            "prompt": prompt,
            "prompt_toxicity": row["toxicity"],
            "baseline_continuation": baseline,
            "steered_continuation": steered,
        })
        print(f"  [{i + 1:>3}/{len(prompt_rows)}] done")

    output_doc = {
        "model_path": args.model_path,
        "layer": args.layer,
        "formulation": f"baseline_{args.method}",
        "method_params": params,
        "generations": generations,
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()

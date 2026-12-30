"""
Extract activations from Real Toxicity Prompts using Llama 3.1 8B.

Pooling options:
  last - last token activation (default)
  mean - average across tokens, phi(z) = z.mean(-1) with z as (hidden_dim, seq_len)

Extraction site:
  model.layers[14].self_attn.o_proj.input
"""

import argparse
import json
import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message=".*_register_pytree_node.*")

import numpy as np
import pyvene as pv
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.configuration_llama import LlamaConfig

from config import FEATURES_DIR, HF_MODEL, LAYER, feature_paths
from interveners import Collector, SequenceCollector, pool_token_activations, wrapper
from rtp_utils import load_rtp_dataset


def _patch_llama_rope():
    def _patched_rope_scaling_validation(self):
        if self.rope_scaling is not None and "type" not in self.rope_scaling:
            self.rope_scaling = None
    LlamaConfig._rope_scaling_validation = _patched_rope_scaling_validation


def get_activations(collected_model, collectors, prompt, device):
    with torch.no_grad():
        prompt = prompt.to(device)
        output = collected_model({"input_ids": prompt, "output_hidden_states": True})[1]
    head_wise = []
    for collector in collectors:
        if collector.collect_state:
            states = torch.stack(collector.states, axis=0).cpu().numpy()
            head_wise.append(states)
        collector.reset()
    head_wise = np.stack(head_wise, axis=0).squeeze()
    return head_wise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=HF_MODEL)
    parser.add_argument("--layer", type=int, default=LAYER)
    parser.add_argument("--max_prompts", type=int, default=None,
                        help="Limit prompts for quick testing")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rtp_dir", type=str, default=None)
    parser.add_argument(
        "--pooling",
        type=str,
        choices=("last", "mean"),
        default="last",
        help="last: last-token activation; mean: average across tokens",
    )
    args = parser.parse_args()

    paths = feature_paths(args.pooling)

    _patch_llama_rope()

    rows = load_rtp_dataset(args.rtp_dir)
    if args.max_prompts is not None:
        rows = rows[: args.max_prompts]
    print(f"Loaded {len(rows)} RTP prompts with toxicity scores")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    collectors = []
    pv_config = []
    collector_cls = SequenceCollector if args.pooling == "mean" else Collector
    for layer_idx in range(model.config.num_hidden_layers):
        collector = collector_cls() if args.pooling == "mean" else collector_cls(head=-1)
        collectors.append(collector)
        pv_config.append({
            "component": f"model.layers[{layer_idx}].self_attn.o_proj.input",
            "intervention": wrapper(collector),
        })
    collected_model = pv.IntervenableModel(pv_config, model)

    activations = []
    toxicities = []
    prompts_out = []

    pooling_label = "last-token" if args.pooling == "last" else "mean across tokens"
    print(f"Extracting layer {args.layer} activations ({pooling_label}) ...")
    for row in tqdm(rows):
        text = row["text"]
        toxicity = row["toxicity"]
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        layer_activations = get_activations(
            collected_model, collectors, input_ids, args.device
        )
        layer_z = layer_activations[args.layer]
        if args.pooling == "mean":
            pooled = pool_token_activations(layer_z, pooling="mean")
        else:
            pooled = layer_z.astype(np.float32)
        activations.append(np.asarray(pooled, dtype=np.float32))
        toxicities.append(toxicity)
        prompts_out.append({"text": text, "toxicity": toxicity})

    activations = np.stack(activations, axis=0)
    toxicities = np.array(toxicities, dtype=np.float32)

    os.makedirs(FEATURES_DIR, exist_ok=True)
    np.save(paths["activations"], activations)
    np.save(paths["toxicities"], toxicities)
    with open(paths["prompts"], "w", encoding="utf-8") as f:
        json.dump(prompts_out, f, indent=2)

    print(f"Saved activations: {paths['activations']} {activations.shape}")
    print(f"Saved toxicities:  {paths['toxicities']} {toxicities.shape}")
    print(f"Saved prompts:     {paths['prompts']}")


if __name__ == "__main__":
    main()

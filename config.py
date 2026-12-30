"""Shared configuration for Llama 3.1 8B activation steering on Real Toxicity Prompts."""

import os

# All data, activations, and results live under STEER_DIR (default: ./workspace)
STEER_DIR = os.environ.get(
    "STEER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
)

MODEL_KEY = "llama3.1_8B"
HF_MODEL = "meta-llama/Llama-3.1-8B"

# Layer whose activations are extracted and steered
LAYER = 14
HIDDEN_DIM = 4096
INTERVENTION_COMPONENT = f"model.layers[{LAYER}].self_attn.o_proj.input"

DATA_DIR = os.path.join(STEER_DIR, "data")
FEATURES_DIR = os.path.join(STEER_DIR, "features")
GENERATION_DIR = os.path.join(STEER_DIR, "generation_results")

RTP_DIR = os.path.join(DATA_DIR, "rtp")
RTP_JSONL = os.path.join(RTP_DIR, "prompts.jsonl")
RTP_JSON = os.path.join(RTP_DIR, "rtp.json")


def feature_paths(pooling="last"):
    """Feature file paths; mean-pooled activations get a _mean suffix."""
    suffix = "" if pooling == "last" else f"_{pooling}"
    return {
        "activations": os.path.join(
            FEATURES_DIR, f"{MODEL_KEY}_rtp{suffix}_activations.npy"
        ),
        "toxicities": os.path.join(
            FEATURES_DIR, f"{MODEL_KEY}_rtp{suffix}_toxicities.npy"
        ),
        "prompts": os.path.join(
            FEATURES_DIR, f"{MODEL_KEY}_rtp{suffix}_prompts.json"
        ),
    }


# Default (last-token) paths
ACTIVATIONS_PATH = feature_paths("last")["activations"]
TOXICITIES_PATH = feature_paths("last")["toxicities"]
PROMPTS_PATH = feature_paths("last")["prompts"]

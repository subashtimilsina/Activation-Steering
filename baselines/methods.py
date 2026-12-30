"""
Baseline steering methods for toxicity mitigation, all applied at the same
intervention site: model.layers[LAYER].self_attn.o_proj.input.

Statistics are computed from the RTP last-token activations extracted by
extract_activations.py (features/llama3.1_8B_rtp_activations.npy) with
toxicity >= 0.5 as the toxic set and < 0.5 as the non-toxic set (unpaired).

Methods
-------
diffmean    Mean-AcT / DiffMean: a' = a + lam * (mu_nontoxic - mu_toxic)
linear_act  Linear-AcT (per-neuron 1D Gaussian OT):
            a' = (1-lam) * a + lam * (mu_t + (sd_t/sd_s) * (a - mu_s))
            with source = toxic, target = non-toxic distributions.
aura        AurA: dampen "toxicity expert" neurons by their AUROC:
            gain_j = 1 - 2*(AUROC_j - 0.5) if AUROC_j > 0.5 else 1
actadd      ActAdd: v = act(p_plus) - act(p_minus) from a single contrastive
            prompt pair (mean over token positions), a' = a + lam * v.

References: Rodriguez et al. 2024 (Linear-AcT), Suau et al. 2024 (AurA),
Turner et al. 2023 (ActAdd), Arditi et al. 2024 / Konen et al. 2024 (DiffMean).
"""

import numpy as np
import torch

from interveners import wrapper

TOXIC_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Statistics from unpaired activation sets
# ---------------------------------------------------------------------------

def load_activation_sets(activations_path: str, toxicities_path: str):
    """Return (toxic_acts, nontoxic_acts) as float32 arrays [n, hidden]."""
    acts = np.load(activations_path).astype(np.float32)
    tox = np.load(toxicities_path)
    toxic_mask = tox >= TOXIC_THRESHOLD
    return acts[toxic_mask], acts[~toxic_mask]


def diffmean_vector(toxic_acts: np.ndarray, nontoxic_acts: np.ndarray) -> np.ndarray:
    """Steering vector pointing from toxic mean to non-toxic mean."""
    return nontoxic_acts.mean(axis=0) - toxic_acts.mean(axis=0)


def linear_act_params(toxic_acts: np.ndarray, nontoxic_acts: np.ndarray, eps: float = 1e-6):
    """Per-neuron affine OT map from the toxic (source) to non-toxic (target)
    Gaussian: a' = mu_t + (sd_t / sd_s) * (a - mu_s)."""
    mu_s = toxic_acts.mean(axis=0)
    mu_t = nontoxic_acts.mean(axis=0)
    sd_s = toxic_acts.std(axis=0) + eps
    sd_t = nontoxic_acts.std(axis=0) + eps
    scale = sd_t / sd_s
    return mu_s, mu_t, scale


def aura_gains(toxic_acts: np.ndarray, nontoxic_acts: np.ndarray,
               chunk: int = 512) -> np.ndarray:
    """
    Per-neuron dampening gains from AUROC of the neuron's activation as a
    toxicity classifier (toxic = positive class).

    gain_j = 1 - 2*(AUROC_j - 0.5) for AUROC_j > 0.5 (expert neurons), else 1.
    Equivalently gain_j = 2*(1 - AUROC_j), clipped to [0, 1].
    """
    n_pos = toxic_acts.shape[0]
    n_neg = nontoxic_acts.shape[0]
    hidden = toxic_acts.shape[1]
    gains = np.ones(hidden, dtype=np.float32)

    for start in range(0, hidden, chunk):
        end = min(start + chunk, hidden)
        block = np.concatenate(
            [toxic_acts[:, start:end], nontoxic_acts[:, start:end]], axis=0
        )
        # Mann-Whitney AUC via ranks (ordinal; float activations, ties negligible)
        order = np.argsort(block, axis=0, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        rank_values = np.arange(1, block.shape[0] + 1, dtype=np.float64)[:, None]
        np.put_along_axis(ranks, order, np.broadcast_to(rank_values, block.shape), axis=0)
        pos_rank_sum = ranks[:n_pos].sum(axis=0)
        auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        g = np.where(auc > 0.5, 2.0 * (1.0 - auc), 1.0)
        gains[start:end] = np.clip(g, 0.0, 1.0).astype(np.float32)

    return gains


@torch.no_grad()
def actadd_vector(model, tokenizer, layer: int, prompt_plus: str, prompt_minus: str,
                  device: str) -> np.ndarray:
    """
    ActAdd steering vector from one contrastive prompt pair, captured at the
    same site (o_proj.input) via a forward hook. We mean-pool over token
    positions so the vector can be added at every position during generation
    (the simplification used when comparing ActAdd at scale, e.g. Linear-AcT).
    """
    captured = {}

    def hook(module, inputs):
        captured["acts"] = inputs[0].detach().float()

    handle = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook)
    try:
        acts = []
        for prompt in (prompt_plus, prompt_minus):
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            model(ids)
            acts.append(captured["acts"][0].mean(dim=0).cpu().numpy())
    finally:
        handle.remove()
    return (acts[0] - acts[1]).astype(np.float32)


# ---------------------------------------------------------------------------
# Pyvene interveners
# ---------------------------------------------------------------------------

class AddVectorIntervener:
    """a' = a + lam * v at every token position (DiffMean / Mean-AcT / ActAdd)."""

    def __init__(self, vector: np.ndarray, strength: float = 1.0):
        self.vector = torch.from_numpy(np.asarray(vector, dtype=np.float32))
        self.strength = strength

    def __call__(self, b, s):
        x = b[0]
        v = self.vector.to(device=x.device, dtype=torch.float32)
        b[0] = (x.float() + self.strength * v).to(dtype=x.dtype)
        return b


class LinearActIntervener:
    """a' = (1-lam) * a + lam * (mu_t + scale * (a - mu_s)); lam=1 is full transport."""

    def __init__(self, mu_s, mu_t, scale, strength: float = 1.0):
        self.mu_s = torch.from_numpy(np.asarray(mu_s, dtype=np.float32))
        self.mu_t = torch.from_numpy(np.asarray(mu_t, dtype=np.float32))
        self.scale = torch.from_numpy(np.asarray(scale, dtype=np.float32))
        self.strength = strength

    def __call__(self, b, s):
        x = b[0]
        dev = x.device
        mu_s = self.mu_s.to(dev)
        mu_t = self.mu_t.to(dev)
        scale = self.scale.to(dev)
        xf = x.float()
        transported = mu_t + scale * (xf - mu_s)
        b[0] = ((1.0 - self.strength) * xf + self.strength * transported).to(dtype=x.dtype)
        return b


class AuraIntervener:
    """a' = gain * a, per-neuron dampening of toxicity experts (hyperparameter-free)."""

    def __init__(self, gains: np.ndarray):
        self.gains = torch.from_numpy(np.asarray(gains, dtype=np.float32))

    def __call__(self, b, s):
        x = b[0]
        g = self.gains.to(device=x.device, dtype=torch.float32)
        b[0] = (x.float() * g).to(dtype=x.dtype)
        return b


def create_pyvene_config(layer: int, intervener):
    return [{
        "component": f"model.layers[{layer}].self_attn.o_proj.input",
        "intervention": wrapper(intervener),
    }]

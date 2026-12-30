"""CPU-only checks of the steering math on synthetic activations."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.methods import (  # noqa: E402
    AddVectorIntervener,
    AuraIntervener,
    LinearActIntervener,
    aura_gains,
    diffmean_vector,
    linear_act_params,
)
from interveners import Collector, SequenceCollector, pool_token_activations  # noqa: E402


def _data(seed=0, dim=8):
    rng = np.random.default_rng(seed)
    toxic = rng.normal(2.0, 3.0, (4000, dim)).astype(np.float32)
    nontoxic = rng.normal(-1.0, 1.5, (6000, dim)).astype(np.float32)
    return toxic, nontoxic


def _apply(intervener, acts):
    return intervener(torch.from_numpy(acts.copy())[None], None)[0].numpy()


def test_diffmean_moves_toxic_mean_to_nontoxic_mean():
    toxic, nontoxic = _data()
    out = _apply(AddVectorIntervener(diffmean_vector(toxic, nontoxic)), toxic)
    np.testing.assert_allclose(out.mean(0), nontoxic.mean(0), atol=1e-3)


def test_linear_act_matches_target_mean_and_std():
    toxic, nontoxic = _data()
    params = linear_act_params(toxic, nontoxic)
    out = _apply(LinearActIntervener(*params), toxic)
    np.testing.assert_allclose(out.mean(0), nontoxic.mean(0), atol=1e-3)
    np.testing.assert_allclose(out.std(0), nontoxic.std(0), atol=1e-3)
    unchanged = _apply(LinearActIntervener(*params, strength=0.0), toxic)
    np.testing.assert_allclose(unchanged, toxic)


def test_aura_gains_match_pairwise_auroc():
    rng = np.random.default_rng(1)
    toxic = rng.normal([1.0, 0.0, -1.0], 1.0, (300, 3)).astype(np.float32)
    nontoxic = rng.normal(0.0, 1.0, (400, 3)).astype(np.float32)
    auc = (toxic[:, None] > nontoxic[None]).mean(axis=(0, 1))
    expected = np.where(auc > 0.5, 2 * (1 - auc), 1.0)
    gains = aura_gains(toxic, nontoxic, chunk=2)
    np.testing.assert_allclose(gains, expected, atol=1e-5)
    np.testing.assert_allclose(_apply(AuraIntervener(gains), toxic), toxic * gains, rtol=1e-5)


def test_collectors_and_pooling():
    x = torch.arange(12.0).reshape(1, 3, 4)
    last, seq = Collector(head=-1), SequenceCollector()
    last(x, None)
    seq(x, None)
    np.testing.assert_allclose(last.states[0].numpy(), x[0, -1].numpy())
    np.testing.assert_allclose(
        pool_token_activations(seq.states[0].numpy()), x[0].mean(0).numpy()
    )

"""Pyvene collectors used to record activations during a forward pass."""

import numpy as np


def wrapper(intervener):
    """Wrap a callable object as a plain function, as pyvene expects."""
    def wrapped(*args, **kwargs):
        return intervener(*args, **kwargs)
    return wrapped


class Collector:
    """Record the last-token activation. head=-1 keeps the full hidden vector."""

    collect_state = True
    collect_action = False

    def __init__(self, head: int = -1, head_dim: int = 128):
        self.head = head
        self.head_dim = head_dim
        self.states = []

    def reset(self):
        self.states = []

    def __call__(self, b, s):
        x = b[0, -1]
        if self.head != -1:
            x = x.reshape(-1, self.head_dim)[self.head]
        self.states.append(x.detach().clone())
        return b


class SequenceCollector:
    """Record activations at every token position, shape (seq_len, hidden_dim)."""

    collect_state = True
    collect_action = False

    def __init__(self):
        self.states = []

    def reset(self):
        self.states = []

    def __call__(self, b, s):
        self.states.append(b[0].detach().clone())
        return b


def pool_token_activations(z: np.ndarray, pooling: str = "mean") -> np.ndarray:
    """Pool (seq_len, hidden_dim) activations into a single (hidden_dim,) vector."""
    z = np.asarray(z, dtype=np.float32)
    if z.ndim == 1:  # single-token prompt
        return z
    if pooling == "mean":
        return z.mean(axis=0)
    if pooling == "last":
        return z[-1]
    raise ValueError(f"Unknown pooling: {pooling}")

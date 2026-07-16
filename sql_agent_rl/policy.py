"""A minimal softmax policy over a discrete tool action space.

A real agentic-RL setup samples actions from an LLM's next-token
distribution. Here the LLM is stood in for by a tiny linear-softmax policy
over hand-built features, which keeps the training loop's *mechanics*
(rollout, score, assign credit, update) identical to the real thing while
staying dependency-free and CPU-fast.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


class SoftmaxPolicy:
    """probs = softmax(W @ features + b)."""

    def __init__(self, n_actions: int, n_features: int, rng: np.random.Generator):
        self.n_actions = n_actions
        self.n_features = n_features
        self.W = rng.normal(scale=0.05, size=(n_actions, n_features))
        self.b = np.zeros(n_actions)

    def probs(self, features: np.ndarray) -> np.ndarray:
        return softmax(self.W @ features + self.b)

    def sample(self, features: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        p = self.probs(features)
        action = int(rng.choice(self.n_actions, p=p))
        return action, float(p[action])

    def greedy(self, features: np.ndarray) -> int:
        return int(np.argmax(self.probs(features)))

    def grad_log_prob(self, features: np.ndarray, action: int) -> tuple[np.ndarray, np.ndarray]:
        """d/d(W,b) of log pi(action | features) -- the REINFORCE score function."""
        p = self.probs(features)
        onehot = np.zeros(self.n_actions)
        onehot[action] = 1.0
        d_logits = onehot - p
        dW = np.outer(d_logits, features)
        db = d_logits
        return dW, db

    def update(self, dW: np.ndarray, db: np.ndarray, lr: float) -> None:
        self.W += lr * dW
        self.b += lr * db

"""Policy interface: reset(seed) then act(obs, info) -> int, one call per agent step."""
from __future__ import annotations

import numpy as np


class Policy:
    name = "base"

    def reset(self, seed: int = 0) -> None:
        pass

    def act(self, obs: np.ndarray, info: dict) -> int:
        raise NotImplementedError


class RandomPersist(Policy):
    """Uniform random action held for a random number of agent steps (action persistence).

    persist_mean=1 gives plain uniform random. Hold lengths are geometric with that mean.
    """

    def __init__(self, n_actions: int, persist_mean: float = 1.0):
        self.n, self.p = n_actions, 1.0 / max(persist_mean, 1.0)
        self.name = f"random_persist{persist_mean:g}"
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.left, self.a = 0, 0

    def act(self, obs, info):
        if self.left <= 0:
            self.a = int(self.rng.integers(self.n))
            self.left = int(self.rng.geometric(self.p))
        self.left -= 1
        return self.a


class LearnedPolicyHook(Policy):
    """Hook for a learned policy: wraps any callable (obs, info) -> action; epsilon-random mix."""

    def __init__(self, fn, n_actions: int, epsilon: float = 0.0):
        self.fn, self.n, self.eps, self.name = fn, n_actions, epsilon, "learned"
        self.reset(0)

    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs, info):
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.n))
        return int(self.fn(obs, info))

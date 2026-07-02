"""Tabular softmax policy with a REINFORCE-style gradient.

The "model" is deliberately tiny -- a (4 states x 4 actions) logit
table -- so every part of the group-relative update is inspectable.
The update rule is the same one used at scale: increase the log-prob
of actions taken in above-average trajectories, decrease it for
below-average ones.
"""

from __future__ import annotations

import numpy as np

from env import ACTIONS, Trajectory

N_STATES = 4
N_ACTIONS = len(ACTIONS)


class SoftmaxPolicy:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.logits = np.zeros((N_STATES, N_ACTIONS))

    def probs(self, state: int) -> np.ndarray:
        z = self.logits[state] - self.logits[state].max()
        p = np.exp(z)
        return p / p.sum()

    def act(self, state: int) -> int:
        return int(self.rng.choice(N_ACTIONS, p=self.probs(state)))

    def act_greedy(self, state: int) -> int:
        return int(np.argmax(self.logits[state]))

    def update(self, group: list[Trajectory], advantages: np.ndarray,
               lr: float = 0.5) -> None:
        """Group-relative policy gradient.

        Every step of a trajectory inherits the trajectory's advantage.
        grad log softmax = one_hot(action) - probs(state).
        """
        grad = np.zeros_like(self.logits)
        for traj, adv in zip(group, advantages):
            for state, action in zip(traj.states, traj.actions):
                p = self.probs(state)
                grad[state] -= adv * p
                grad[state, action] += adv
        self.logits += lr * grad / max(len(group), 1)

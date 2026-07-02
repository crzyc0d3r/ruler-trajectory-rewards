"""A tiny multi-step tool environment for a lookup agent.

The task: a user asks for a fact about a topic. The correct fact is only
available after the agent SEARCHes for the relevant document and READs
it. Answering before reading is a blind guess that is almost always
wrong. Episodes are capped at a few steps, so wasted actions (NOOPs,
re-searching) crowd out the chance to finish the job.

The environment never exposes a reward function. It only records what
happened -- a Trajectory -- which is exactly what a trajectory-ranking
judge needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACTIONS = ["SEARCH", "READ", "ANSWER", "NOOP"]
SEARCH, READ, ANSWER, NOOP = range(4)

N_FACTS = 20      # answering blind succeeds with probability 1/N_FACTS
MAX_STEPS = 5


@dataclass
class Trajectory:
    """Complete record of one agent run (states, actions, outcome)."""

    states: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    answered: bool = False
    answer_correct: bool = False

    @property
    def n_steps(self) -> int:
        return len(self.actions)

    def render(self) -> str:
        """Human-readable transcript, the kind of thing an LLM judge reads."""
        steps = " -> ".join(ACTIONS[a] for a in self.actions)
        outcome = (
            "correct answer" if self.answer_correct
            else "wrong answer" if self.answered
            else "never answered"
        )
        return f"[{steps}] ({outcome})"


class LookupEnv:
    """State is (has_searched, has_read), encoded as an int in 0..3."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    @staticmethod
    def encode(has_searched: bool, has_read: bool) -> int:
        return int(has_searched) + 2 * int(has_read)

    def rollout(self, policy) -> Trajectory:
        """Run one episode with ``policy(state) -> action``."""
        traj = Trajectory()
        has_searched = False
        has_read = False

        for _ in range(MAX_STEPS):
            state = self.encode(has_searched, has_read)
            action = policy(state)
            traj.states.append(state)
            traj.actions.append(action)

            if action == SEARCH:
                has_searched = True
            elif action == READ:
                # Reading only works once search surfaced a document.
                if has_searched:
                    has_read = True
            elif action == ANSWER:
                traj.answered = True
                if has_read:
                    traj.answer_correct = True
                else:
                    # Blind guess over N_FACTS possible facts.
                    traj.answer_correct = bool(
                        self.rng.random() < 1.0 / N_FACTS
                    )
                break
            # NOOP burns a step.

        return traj

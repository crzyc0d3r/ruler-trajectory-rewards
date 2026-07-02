"""A trajectory-ranking judge in the style of RULER.

RULER (Relative Universal LLM-Elicited Rewards) removes hand-written
reward functions by handing a *group* of full agent trajectories to an
LLM judge and asking which attempt best achieved the goal. Two insights
make this work:

1. Judges are unreliable at absolute scoring ("rate this 0-10") but far
   more reliable at relative comparison ("which of these 4 attempts best
   achieved the goal?").
2. Group-relative policy optimization only consumes *relative* scores
   anyway, so the judge's absolute calibration never matters.

This module is a deterministic stand-in for the LLM judge so the demo
runs offline on CPU. It looks only at the trajectory transcript (goal
achieved? how much wasted effort?) -- the same information a real judge
would read -- and then converts the comparison into rank-based scores
in [0, 1]. Swap ``heuristic_quality`` for an LLM call to get the real
thing.
"""

from __future__ import annotations

import numpy as np

from env import MAX_STEPS, Trajectory


def heuristic_quality(traj: Trajectory) -> float:
    """Stand-in for the judge's holistic reading of one transcript.

    Not a reward function the *agent* ever sees -- it exists only inside
    the judge, the way task understanding exists inside an LLM judge.
    """
    quality = 0.0
    if traj.answer_correct:
        quality += 1.0
    elif traj.answered:
        quality += 0.1  # at least it committed to an answer
    # Prefer concise trajectories: fewer steps is better.
    quality += 0.05 * (MAX_STEPS - traj.n_steps)
    return quality


def rank_scores(group: list[Trajectory],
                rng: np.random.Generator) -> np.ndarray:
    """Rank the group best-to-worst and map ranks to scores in [0, 1].

    Ties are broken randomly, mimicking judge noise between attempts it
    genuinely cannot distinguish.
    """
    n = len(group)
    qualities = np.array([heuristic_quality(t) for t in group])
    tiebreak = rng.random(n)
    order = np.lexsort((tiebreak, qualities))  # ascending
    scores = np.empty(n)
    scores[order] = np.linspace(0.0, 1.0, n)
    return scores


def advantages_from_scores(scores: np.ndarray) -> np.ndarray:
    """GRPO-style group normalization: (score - mean) / std.

    Because of this normalization, any order-preserving rescaling of the
    judge's scores (x10, +5, ranks instead of raw values) produces the
    same advantages -- only the ordering drives learning.
    """
    std = scores.std()
    if std < 1e-8:
        return np.zeros_like(scores)
    return (scores - scores.mean()) / std

"""Reward-free reinforcement fine-tuning loop, in miniature.

Per iteration:
  1. sample a GROUP of trajectories from the current policy,
  2. hand the group to the trajectory-ranking judge (no labels, no
     hand-written reward function exposed to the agent),
  3. normalize the judge's scores within the group into advantages,
  4. reinforce above-average trajectories, suppress below-average ones.

Usage:
    python train.py
"""

from __future__ import annotations

import numpy as np

from env import LookupEnv
from judge import advantages_from_scores, rank_scores
from policy import SoftmaxPolicy

GROUP_SIZE = 6
ITERATIONS = 300
EVAL_EPISODES = 300
SEED = 0


def success_rate(env: LookupEnv, policy: SoftmaxPolicy, episodes: int) -> float:
    wins = 0
    for _ in range(episodes):
        traj = env.rollout(policy.act)
        wins += traj.answer_correct
    return wins / episodes


def main() -> None:
    rng = np.random.default_rng(SEED)
    env = LookupEnv(rng)
    policy = SoftmaxPolicy(rng)

    print(f"group size {GROUP_SIZE}, {ITERATIONS} iterations, "
          "no labels, no hand-written agent-side reward\n")
    print(f"{'iter':>5} | {'success rate':>12} | sample trajectory")
    print("-" * 70)

    for it in range(ITERATIONS + 1):
        if it % 50 == 0:
            rate = success_rate(env, policy, EVAL_EPISODES)
            sample = env.rollout(policy.act)
            print(f"{it:>5} | {rate:>12.2f} | {sample.render()}")
        if it == ITERATIONS:
            break

        group = [env.rollout(policy.act) for _ in range(GROUP_SIZE)]
        scores = rank_scores(group, rng)
        advantages = advantages_from_scores(scores)
        policy.update(group, advantages)

    # Show that only the ordering of judge scores matters.
    group = [env.rollout(policy.act) for _ in range(GROUP_SIZE)]
    scores = rank_scores(group, rng)
    a1 = advantages_from_scores(scores)
    a2 = advantages_from_scores(100.0 * scores + 5.0)
    print("\nScale invariance check (same group, judge scores x100 + 5):")
    print(f"  max |advantage difference| = {np.abs(a1 - a2).max():.2e}")

    greedy = env.rollout(policy.act_greedy)
    print(f"\nGreedy policy after training: {greedy.render()}")


if __name__ == "__main__":
    main()

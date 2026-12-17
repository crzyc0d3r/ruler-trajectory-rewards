# Ranking agent trajectories with RULER

A CPU-only NumPy demo of **reinforcement fine-tuning for multi-step agents**: group-relative policy optimization
(GRPO-style) driven by a judge that *ranks whole trajectories* instead
of a hand-written reward function — the core idea behind
[RULER](https://github.com/OpenPipe/ART) (Relative Universal
LLM-Elicited Rewards) in the ART (Agent Reinforcement Trainer) project.

## Why this matters

Supervised fine-tuning teaches a model what to say; it does not teach a
multi-step agent how to *succeed* at searching, calling tools, and
reasoning across turns. Reinforcement fine-tuning does — but its
classic bottleneck is the reward function: every new agent task used to
need labeled answers, test suites, or bespoke reward engineering.

Two observations remove that bottleneck:

1. **Judges are bad at absolute scores, good at comparisons.** "Rate
   this 0–10" is inconsistent; "which of these attempts best achieved
   the goal?" is reliable.
2. **Group-relative optimization only consumes relative scores.** GRPO
   samples a group of attempts, normalizes scores within the group
   using $`A_i=(s_i-\mu)/\sigma`$, and reinforces above-average behavior.
   Here $`\mu`$ and $`\sigma`$ are the group mean and standard deviation.
   If $`\sigma`$ is below $`10^{-8}`$, all advantages are zero. Scaling scores
   from 0.3/0.5/0.7 to 30/50/70 leaves the normalized advantages unchanged.

So: sample a group of full agent trajectories, have a judge rank them,
use the ranks as rewards. No labels, no reward engineering.

This repo shrinks that pipeline to a few hundred lines. The "agent" is
a 4×4 softmax logit table, the environment is a lookup task where the
right strategy is SEARCH → READ → ANSWER (answering blind is a 1-in-20
guess), and the judge is a deterministic stand-in that reads only the
trajectory transcript. Training takes seconds and the success rate
climbs from ~5% to ~100% without the agent ever seeing a per-step
reward.

## Code map

| File | Purpose |
|---|---|
| `env.py` | Multi-step tool environment (SEARCH/READ/ANSWER/NOOP) that records trajectories and exposes **no reward function** |
| `policy.py` | Tabular softmax policy + group-relative REINFORCE update |
| `judge.py` | Trajectory-ranking judge: heuristic transcript reading → rank-based scores in [0,1] → normalized advantages |
| `train.py` | The outer loop: sample group → judge ranks → advantages → policy update; plus a scale-invariance check |
| `requirements.txt` | numpy only |

## How the loop fits together

![Ranking agent trajectories with RULER · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python train.py
```

Expected output: success rate near chance (~0.05) at iteration 0,
rising to ~1.00; a scale-invariance check showing that rescaling judge
scores leaves the advantages bit-identical; and a greedy rollout ending
in `[SEARCH -> READ -> ANSWER] (correct answer)`.

## Swapping in a real judge

`judge.heuristic_quality` is the only piece that is a stand-in. In a
production setup you replace it with an LLM call that receives the
rendered transcripts (`Trajectory.render()`) for the whole group and
returns a ranking — exactly what RULER does inside
[ART](https://github.com/OpenPipe/ART), which pairs this judging scheme
with vLLM inference and LoRA-based GRPO training for real models.

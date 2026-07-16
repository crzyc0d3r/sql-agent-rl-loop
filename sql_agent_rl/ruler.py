"""A structural analogue of RULER (Relative Universal LLM-Elicited Reward).

The real RULER asks an LLM judge to rank a *group* of rollouts sampled for
the same prompt relative to each other, instead of requiring a hand-written
reward function, and deduplicates rollouts that share an identical prefix
so the judge is not asked to re-score the same partial trajectory twice.

There is no LLM judge here, so `judge_fn` is a plain Python callable
(typically one of the functions in reward.py) standing in for the judge.
What we keep faithful is the mechanic: score a trajectory once, broadcast
that score to every duplicate, then convert the raw scores into a
*relative* (group-centered, standardized) advantage -- the same shape of
signal GRPO-style trainers consume.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .trajectory import Trajectory

JudgeFn = Callable[[Trajectory], float]


def _dedup_key(traj: Trajectory) -> tuple:
    """Two trajectories are "the same" for judging purposes if they took
    the same actions, i.e. share a full action prefix. In this two-step
    environment that is just the (first_hop, second_hop) action pair; in a
    longer-horizon, token-level agent it would be the shared prefix of the
    whole action/tool-call sequence."""
    return (traj.task.task_id, traj.first_hop_action, traj.second_hop_action)


def group_relative_scores(
    trajectories: Sequence[Trajectory],
    judge_fn: JudgeFn,
) -> tuple[np.ndarray, int]:
    """Score a group of same-task rollouts relative to each other.

    Returns (advantages, judge_calls): advantages[i] corresponds to
    trajectories[i], and judge_calls is how many times judge_fn was
    actually invoked (<= len(trajectories) thanks to dedup).
    """
    if not trajectories:
        return np.array([]), 0

    task_id = trajectories[0].task.task_id
    if any(t.task.task_id != task_id for t in trajectories):
        raise ValueError("group_relative_scores expects a single-task group")

    cache: dict[tuple, float] = {}
    judge_calls = 0
    raw_scores = np.zeros(len(trajectories))

    for i, traj in enumerate(trajectories):
        key = _dedup_key(traj)
        if key not in cache:
            cache[key] = judge_fn(traj)
            judge_calls += 1
        raw_scores[i] = cache[key]

    advantages = raw_scores - raw_scores.mean()
    std = raw_scores.std()
    if std > 1e-8:
        advantages = advantages / std

    return advantages, judge_calls

"""A trajectory is the unit of training: one full rollout through the
two-decision environment, holding everything needed to score it later and
assign credit to each individual decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .environment import Task, N_TASKS, N_FIRST_HOP, call_first_hop, call_second_hop
from .policy import SoftmaxPolicy


def task_features(task: Task) -> np.ndarray:
    """One-hot task id -- a stand-in for an LLM's encoding of the question."""
    f = np.zeros(N_TASKS)
    f[task.task_id] = 1.0
    return f


def second_hop_features(task_feat: np.ndarray, first_hop_action: int) -> np.ndarray:
    """Second decision is conditioned on the question *and* on the tool call
    the agent already made, matching how an autoregressive agent decides
    its next action from everything in context so far."""
    fh_onehot = np.zeros(N_FIRST_HOP)
    fh_onehot[first_hop_action] = 1.0
    return np.concatenate([task_feat, fh_onehot])


@dataclass
class Trajectory:
    task: Task
    first_hop_action: int
    second_hop_action: int
    first_hop_features: np.ndarray
    second_hop_features: np.ndarray
    customer_seen: str
    final_answer: float
    correct: bool
    first_hop_correct: bool


def rollout(
    task: Task,
    policy_fh: SoftmaxPolicy,
    policy_sh: SoftmaxPolicy,
    rng: np.random.Generator,
    greedy: bool = False,
) -> Trajectory:
    tfeat = task_features(task)

    fh_action = policy_fh.greedy(tfeat) if greedy else policy_fh.sample(tfeat, rng)[0]
    customer = call_first_hop(fh_action)
    shfeat = second_hop_features(tfeat, fh_action)

    sh_action = policy_sh.greedy(shfeat) if greedy else policy_sh.sample(shfeat, rng)[0]
    answer = call_second_hop(sh_action, customer)

    gold = task.gold_answer
    correct = abs(answer - gold) < 1e-6

    return Trajectory(
        task=task,
        first_hop_action=fh_action,
        second_hop_action=sh_action,
        first_hop_features=tfeat,
        second_hop_features=shfeat,
        customer_seen=customer,
        final_answer=answer,
        correct=correct,
        first_hop_correct=(fh_action == task.correct_first_hop),
    )

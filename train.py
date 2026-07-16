#!/usr/bin/env python3
"""Rollout -> score -> assign credit -> update, run end to end.

Usage:
    python train.py
    python train.py --iters 300 --group-size 8 --seed 0
    python train.py --reward process

This trains three independent policy pairs side by side, one per credit
assignment strategy (uniform / last_step_only / process_weighted), on
freshly sampled rollouts each iteration, and prints an accuracy comparison
at the end so the effect of credit assignment on convergence is directly
visible.
"""

from __future__ import annotations

import argparse

import numpy as np

from sql_agent_rl.environment import TASKS, N_TASKS, N_FIRST_HOP, N_SECOND_HOP
from sql_agent_rl.policy import SoftmaxPolicy
from sql_agent_rl.trajectory import rollout
from sql_agent_rl.reward import outcome_reward, process_informed_reward
from sql_agent_rl.ruler import group_relative_scores
from sql_agent_rl.credit_assignment import assign_credit, STRATEGIES


def evaluate(policy_fh: SoftmaxPolicy, policy_sh: SoftmaxPolicy, rng: np.random.Generator) -> float:
    correct = 0
    for task in TASKS:
        traj = rollout(task, policy_fh, policy_sh, rng, greedy=True)
        correct += int(traj.correct)
    return correct / len(TASKS)


def train_one_strategy(strategy, reward_fn, iters, group_size, lr, seed, log_interval):
    rng = np.random.default_rng(seed)
    policy_fh = SoftmaxPolicy(N_FIRST_HOP, N_TASKS, rng)
    policy_sh = SoftmaxPolicy(N_SECOND_HOP, N_TASKS + N_FIRST_HOP, rng)

    history: list[tuple[int, float]] = []

    for it in range(1, iters + 1):
        dW_fh = np.zeros_like(policy_fh.W)
        db_fh = np.zeros_like(policy_fh.b)
        dW_sh = np.zeros_like(policy_sh.W)
        db_sh = np.zeros_like(policy_sh.b)
        n_updates = 0

        for task in TASKS:
            group = [rollout(task, policy_fh, policy_sh, rng) for _ in range(group_size)]
            advantages, _judge_calls = group_relative_scores(group, reward_fn)

            for traj, adv in zip(group, advantages):
                a_fh, a_sh = assign_credit(traj, float(adv), strategy)

                gW, gb = policy_fh.grad_log_prob(traj.first_hop_features, traj.first_hop_action)
                dW_fh += a_fh * gW
                db_fh += a_fh * gb

                gW, gb = policy_sh.grad_log_prob(traj.second_hop_features, traj.second_hop_action)
                dW_sh += a_sh * gW
                db_sh += a_sh * gb
                n_updates += 1

        policy_fh.update(dW_fh / n_updates, db_fh / n_updates, lr)
        policy_sh.update(dW_sh / n_updates, db_sh / n_updates, lr)

        if it % log_interval == 0 or it == iters:
            acc = evaluate(policy_fh, policy_sh, rng)
            history.append((it, acc))

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=15)
    parser.add_argument("--reward", choices=["outcome", "process"], default="outcome",
                         help="judge/reward function RULER scores each rollout with")
    args = parser.parse_args()

    reward_fn = outcome_reward if args.reward == "outcome" else process_informed_reward

    print(f"Training on {N_TASKS} tasks, group size {args.group_size}, "
          f"reward={args.reward}, {args.iters} iterations\n")

    for strategy in STRATEGIES:
        history = train_one_strategy(
            strategy, reward_fn, args.iters, args.group_size, args.lr, args.seed, args.log_interval
        )
        final_acc = history[-1][1]
        trace = " ".join(f"{a:.0%}" for _, a in history)
        print(f"[{strategy:>16}] final eval accuracy = {final_acc:.0%}   trace: {trace}")

    print("\nCredit assignment strategy changes what the *first* decision "
          "learns from a single pass/fail signal at the end of the "
          "trajectory -- see sql_agent_rl/credit_assignment.py.")


if __name__ == "__main__":
    main()

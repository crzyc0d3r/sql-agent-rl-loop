"""Two ways to score a trajectory, matching the newsletter's distinction
between outcome-based and process-informed scoring.
"""

from __future__ import annotations

from .trajectory import Trajectory


def outcome_reward(traj: Trajectory) -> float:
    """Only the final answer matters. Sparse, but trivial to define -- the
    "verifiable reward" style: 1.0 if correct, else 0.0."""
    return 1.0 if traj.correct else 0.0


def process_informed_reward(traj: Trajectory) -> float:
    """Outcome reward plus partial credit for getting the *first* decision
    right, even when the trajectory does not end up correct. Denser
    signal, but requires knowing what "right" looks like at each step,
    which is not always available outside a toy environment."""
    outcome = 1.0 if traj.correct else 0.0
    process_bonus = 0.3 if traj.first_hop_correct else 0.0
    return outcome + process_bonus

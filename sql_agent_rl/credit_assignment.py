"""Turn one trajectory-level advantage into a pair of per-step advantages.

This is the credit assignment problem from the newsletter: a trajectory
made two decisions (which customer to resolve, which aggregate to apply)
but produces only a single pass/fail signal at the end. Which step should
be pushed up, and which pushed down?
"""

from __future__ import annotations

from .trajectory import Trajectory

Strategy = str  # "uniform" | "last_step_only" | "process_weighted"

STRATEGIES: tuple[Strategy, ...] = ("uniform", "last_step_only", "process_weighted")


def assign_credit(traj: Trajectory, advantage: float, strategy: Strategy) -> tuple[float, float]:
    """Return (first_hop_advantage, second_hop_advantage)."""
    if strategy == "uniform":
        # Naive REINFORCE: every step in the trajectory gets the same
        # blame/credit for the final outcome.
        return advantage, advantage

    if strategy == "last_step_only":
        # Only the step that produced the final answer gets updated; the
        # first decision never learns anything from the outcome at all.
        return 0.0, advantage

    if strategy == "process_weighted":
        # Use the (known-in-this-toy-env) correctness of the first hop as
        # its own dense signal, and reserve the trajectory-level relative
        # advantage for the step that actually produced the final number.
        first_hop_advantage = 1.0 if traj.first_hop_correct else -1.0
        return first_hop_advantage, advantage

    raise ValueError(f"unknown credit assignment strategy: {strategy!r}")

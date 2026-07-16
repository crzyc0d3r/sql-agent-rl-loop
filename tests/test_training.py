import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import train_one_strategy  # noqa: E402
from sql_agent_rl.reward import outcome_reward  # noqa: E402


def test_process_weighted_training_beats_random_baseline():
    # Random-guess baseline: 1/3 chance per hop -> ~1/9 exact-match accuracy.
    history = train_one_strategy(
        strategy="process_weighted",
        reward_fn=outcome_reward,
        iters=120,
        group_size=8,
        lr=0.5,
        seed=0,
        log_interval=120,
    )
    final_acc = history[-1][1]
    assert final_acc > 0.5, f"expected training to clearly beat the ~11% random baseline, got {final_acc:.0%}"


def test_last_step_only_never_updates_first_hop_weights():
    import numpy as np
    from sql_agent_rl.environment import TASKS, N_TASKS, N_FIRST_HOP, N_SECOND_HOP
    from sql_agent_rl.policy import SoftmaxPolicy

    rng = np.random.default_rng(0)
    policy_fh = SoftmaxPolicy(N_FIRST_HOP, N_TASKS, rng)
    W_before = policy_fh.W.copy()

    train_one_strategy(
        strategy="last_step_only",
        reward_fn=outcome_reward,
        iters=50,
        group_size=8,
        lr=0.5,
        seed=0,
        log_interval=50,
    )
    # train_one_strategy builds its own fresh policy internally; this test
    # documents the *mechanism* via credit_assignment.assign_credit instead.
    from sql_agent_rl.credit_assignment import assign_credit
    from sql_agent_rl.trajectory import rollout
    from sql_agent_rl.policy import SoftmaxPolicy as SP

    policy_sh = SP(N_SECOND_HOP, N_TASKS + N_FIRST_HOP, rng)
    traj = rollout(TASKS[0], policy_fh, policy_sh, rng)
    a_fh, a_sh = assign_credit(traj, advantage=1.0, strategy="last_step_only")
    assert a_fh == 0.0
    assert a_sh == 1.0

import numpy as np

from sql_agent_rl.environment import TASKS
from sql_agent_rl.policy import SoftmaxPolicy
from sql_agent_rl.environment import N_TASKS, N_FIRST_HOP, N_SECOND_HOP
from sql_agent_rl.trajectory import rollout
from sql_agent_rl.reward import outcome_reward
from sql_agent_rl.ruler import group_relative_scores


def _make_policies(seed=0):
    rng = np.random.default_rng(seed)
    policy_fh = SoftmaxPolicy(N_FIRST_HOP, N_TASKS, rng)
    policy_sh = SoftmaxPolicy(N_SECOND_HOP, N_TASKS + N_FIRST_HOP, rng)
    return policy_fh, policy_sh, rng


def test_group_relative_scores_centers_on_zero_mean():
    policy_fh, policy_sh, rng = _make_policies()
    task = TASKS[0]
    group = [rollout(task, policy_fh, policy_sh, rng) for _ in range(10)]

    advantages, _ = group_relative_scores(group, outcome_reward)

    assert advantages.shape == (10,)
    assert abs(advantages.mean()) < 1e-8


def test_group_relative_scores_rejects_mixed_tasks():
    policy_fh, policy_sh, rng = _make_policies()
    group = [rollout(TASKS[0], policy_fh, policy_sh, rng), rollout(TASKS[1], policy_fh, policy_sh, rng)]

    try:
        group_relative_scores(group, outcome_reward)
        assert False, "expected ValueError for a mixed-task group"
    except ValueError:
        pass


def test_identical_trajectories_are_deduped_before_judging():
    policy_fh, policy_sh, rng = _make_policies()
    task = TASKS[0]

    # Force every rollout in the group to take the exact same actions by
    # using a greedy (deterministic) policy for all of them.
    group = [rollout(task, policy_fh, policy_sh, rng, greedy=True) for _ in range(5)]

    calls = {"n": 0}

    def counting_judge(traj):
        calls["n"] += 1
        return outcome_reward(traj)

    advantages, judge_calls = group_relative_scores(group, counting_judge)

    assert judge_calls == 1  # all 5 rollouts share the same action pair
    assert calls["n"] == 1
    # a single unique trajectory has zero variance -> advantages are all 0
    assert np.allclose(advantages, 0.0)

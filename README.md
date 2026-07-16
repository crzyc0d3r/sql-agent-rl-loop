# sql-agent-rl-loop

A minimal, dependency-light (just `numpy`) implementation of the full
**rollout → score → assign credit → update** loop used to train tool-calling
agents with reinforcement learning — the same loop libraries like
[OpenPipe/ART](https://github.com/OpenPipe/ART) run at full scale with a real
LLM and a real judge.

The agent here answers questions against a toy `orders` table by calling two
tools in sequence (an "SQL agent"): first it resolves *which customer* the
question is about, then it applies an aggregate to that customer. Both
decisions are learned purely from a pass/fail signal at the end of the
episode — no labeled intermediate steps, no hand-written per-step reward.

## Why this exists

An LLM agent that only ever follows a system prompt can't be pushed to do
more of what you want and less of what you don't across thousands of
attempts — that needs an actual training signal. This project is a
from-scratch, runnable-in-under-a-second version of the mechanics behind
that kind of training:

- **Environment** — a fixed action space of tools, a short multi-step
  trajectory, a reward that's only known once the episode ends.
- **Trajectories** — the unit of training: one rollout's full sequence of
  decisions, not a single action.
- **Outcome vs. process-informed scoring** — reward only the final answer,
  or also give partial credit for an individually-correct intermediate step.
- **RULER-style relative scoring, with prefix deduplication** — score a
  group of same-task rollouts relative to each other instead of needing an
  absolute reward function, and never re-score two rollouts that took
  identical actions.
- **The credit assignment problem** — a trajectory produces one pass/fail
  signal for *n* decisions. Which decision earned it?

The included training run makes the last point concrete: it trains three
otherwise-identical policies that differ only in how they assign credit, and
one of them (`last_step_only`) never learns its first decision at all —
provably, not just in theory — which tanks its accuracy while the other two
converge to 100%.

## Code map

| File | Responsibility |
|---|---|
| `sql_agent_rl/toy_db.py` | The in-memory `orders` table and the six "tool" functions (three resolve a customer, three aggregate for a customer). Stands in for a real SQL database + query tools. |
| `sql_agent_rl/environment.py` | `Task` definitions (question + which two tools are actually correct) and the two-hop action space. |
| `sql_agent_rl/policy.py` | `SoftmaxPolicy` — a tiny linear-softmax policy standing in for an LLM's next-action distribution, with sampling and the REINFORCE score-function gradient. |
| `sql_agent_rl/trajectory.py` | `rollout()` — runs one episode (pick a tool, observe, pick a second tool, observe, compare to gold) and packages it as a `Trajectory`. |
| `sql_agent_rl/reward.py` | `outcome_reward` (final-answer-only) and `process_informed_reward` (+ bonus for a correct first hop). |
| `sql_agent_rl/ruler.py` | `group_relative_scores()` — the RULER analogue: dedupe identical rollouts before "judging," then center/standardize scores across the group into a relative advantage. |
| `sql_agent_rl/credit_assignment.py` | `assign_credit()` — turns one trajectory-level advantage into per-step advantages, under three strategies (`uniform`, `last_step_only`, `process_weighted`). |
| `train.py` | Ties it together: for each task, roll out a group, score it with RULER, assign credit, accumulate a policy-gradient update — repeated for all three credit-assignment strategies so their end accuracy can be compared directly. |
| `tests/` | Correctness checks for the toy DB, RULER's dedup + centering behavior, and an end-to-end regression test that training actually beats a random baseline. |

## How the pieces fit together

```mermaid
flowchart TD
    subgraph Episode["one rollout (sql_agent_rl/trajectory.py)"]
        Q[Task / question] --> P1[policy_fh: pick first-hop tool]
        P1 --> T1[toy_db: resolve a customer]
        T1 --> P2[policy_sh: pick second-hop tool]
        P2 --> T2[toy_db: aggregate for that customer]
        T2 --> A[final answer]
    end

    A --> CMP{answer == gold?}
    CMP --> TRAJ[Trajectory: actions + correctness]

    TRAJ -->|K rollouts, same task| GROUP[group of trajectories]
    GROUP --> RULER["ruler.group_relative_scores()\ndedup identical rollouts, then center/standardize"]
    RULER --> ADV[per-trajectory relative advantage]

    ADV --> CREDIT["credit_assignment.assign_credit()\nuniform / last_step_only / process_weighted"]
    CREDIT --> G1[advantage for first-hop decision]
    CREDIT --> G2[advantage for second-hop decision]

    G1 --> UPDATE[policy.update: REINFORCE gradient step]
    G2 --> UPDATE
    UPDATE -->|repeat for N iterations| P1
```

## Run it

```bash
pip install -r requirements.txt
python train.py
```

Optional flags:

```bash
python train.py --iters 300 --group-size 8 --seed 0
python train.py --reward process   # use process-informed scoring instead of outcome-only
```

Actual output from `python train.py` (default settings, `--seed 0`):

```
Training on 6 tasks, group size 8, reward=outcome, 150 iterations

[         uniform] final eval accuracy = 100%   trace: 83% 100% 100% 100% 100% 100% 100% 100% 100% 100%
[  last_step_only] final eval accuracy = 0%   trace: 0% 0% 0% 0% 0% 0% 0% 0% 0% 0%
[process_weighted] final eval accuracy = 100%   trace: 83% 100% 100% 100% 100% 100% 100% 100% 100% 100%
```

`last_step_only` gets stuck at 0% because its first-hop policy weights
provably never move (its assigned advantage is always `0.0` — see
`credit_assignment.py`), so it's stuck with whatever its random
initialization happened to produce. `uniform` and `process_weighted` both
give the first decision a real learning signal and converge to 100%.

### Tests

```bash
pip install pytest
pytest tests/ -v
```

## Simplifications, on purpose

- The "LLM" is a two-layer softmax policy over a one-hot question ID, not an
  actual language model — this keeps the whole loop CPU-only and
  reproducible in under a second, while preserving the rollout / score /
  credit-assign / update mechanics exactly.
- The "judge" in `ruler.py` is a plain Python function (`reward.py`)
  instead of an LLM call, since there's no model or API key here to judge
  with. The dedup + relative-scoring mechanics are unchanged.
- The environment is two decisions deep, not an open-ended multi-turn agent
  loop — enough to make credit assignment a real, measurable problem
  without needing a token-level trajectory representation.

## Related

- [OpenPipe/ART](https://github.com/OpenPipe/ART) — the real agent
  reinforcement-training library (with RULER) this project's mechanics are
  modeled after.

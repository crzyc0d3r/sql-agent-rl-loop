"""Task definitions and the two-hop "SQL agent" environment.

Every episode requires exactly two tool-call decisions:

  1. which FIRST_HOP tool to call, to resolve the customer the question
     is actually about
  2. which SECOND_HOP tool to call, applied to that customer, to produce
     the final numeric answer

That mirrors the newsletter's description of an RL environment for an LLM
agent: a fixed action space of tools, a short multi-step trajectory, and a
reward that is only fully known once the episode ends.
"""

from __future__ import annotations

from dataclasses import dataclass

from .toy_db import (
    FIRST_HOP_TOOLS,
    FIRST_HOP_NAMES,
    SECOND_HOP_TOOLS,
    SECOND_HOP_NAMES,
)

N_FIRST_HOP = len(FIRST_HOP_TOOLS)
N_SECOND_HOP = len(SECOND_HOP_TOOLS)


@dataclass(frozen=True)
class Task:
    task_id: int
    question: str
    correct_first_hop: int
    correct_second_hop: int

    @property
    def gold_answer(self) -> float:
        customer = FIRST_HOP_TOOLS[self.correct_first_hop]()
        return SECOND_HOP_TOOLS[self.correct_second_hop](customer)


TASKS: tuple[Task, ...] = (
    Task(0, "How much has our most frequent customer paid in total?", 0, 0),
    Task(1, "How much does our most frequent customer have pending?", 0, 1),
    Task(2, "How many orders has our highest-paying customer placed?", 1, 2),
    Task(3, "How much has our highest-paying customer paid in total?", 1, 0),
    Task(4, "How many orders has our most-refunded customer placed?", 2, 2),
    Task(5, "How much pending amount does our most-refunded customer have?", 2, 1),
)

N_TASKS = len(TASKS)


def call_first_hop(action: int) -> str:
    return FIRST_HOP_TOOLS[action]()


def call_second_hop(action: int, customer: str) -> float:
    return SECOND_HOP_TOOLS[action](customer)


def describe_action(first_hop: int, second_hop: int) -> str:
    return f"{FIRST_HOP_NAMES[first_hop]}() -> {SECOND_HOP_NAMES[second_hop]}(customer)"

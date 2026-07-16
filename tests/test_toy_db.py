from sql_agent_rl.environment import TASKS
from sql_agent_rl.toy_db import (
    most_frequent_customer,
    highest_paying_customer,
    most_refunded_customer,
    total_paid,
    total_pending,
    order_count,
)


def test_most_frequent_customer_is_alice():
    # alice: 6 orders, bob: 3 orders, carol: 4 orders -> alice
    assert most_frequent_customer() == "alice"


def test_highest_paying_customer_is_bob():
    # bob paid orders: 500 + 400 = 900 (highest paid total)
    assert highest_paying_customer() == "bob"


def test_most_refunded_customer_is_carol():
    # carol has 2 refunded orders vs 0 for alice and bob
    assert most_refunded_customer() == "carol"


def test_second_hop_tools_match_manual_totals():
    assert total_paid("alice") == 145.0  # 40+35+30+25+15
    assert total_pending("alice") == 45.0
    assert order_count("bob") == 3.0


def test_second_hop_values_are_unique_per_customer():
    # This is what makes the environment's credit assignment problem real:
    # every (tool, customer) pair below must map to a distinct number, so
    # resolving the wrong customer at hop one can never "accidentally"
    # produce the right final answer at hop two.
    values = [
        total_paid("alice"), total_paid("bob"), total_paid("carol"),
        total_pending("alice"), total_pending("bob"), total_pending("carol"),
        order_count("alice"), order_count("bob"), order_count("carol"),
    ]
    assert len(values) == len(set(values))


def test_every_task_has_a_well_defined_gold_answer():
    for task in TASKS:
        gold = task.gold_answer
        assert isinstance(gold, float)
        assert gold >= 0.0

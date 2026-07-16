"""In-memory toy order database and the "tool" functions an agent can call.

This stands in for a real SQL database plus a set of SQL-query tools. Each
function below is the Python equivalent of one templated SQL query. The
agent never calls these functions directly -- it only ever picks a discrete
tool index and receives back whatever value the tool returns, exactly like
an LLM agent calling a tool through a JSON schema.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Order:
    customer: str
    amount: float
    status: str  # one of "paid", "pending", "refunded"


ORDERS: tuple[Order, ...] = (
    # alice: most orders (6), modest paid total, no refunds
    Order("alice", 40.0, "paid"),
    Order("alice", 35.0, "paid"),
    Order("alice", 30.0, "paid"),
    Order("alice", 45.0, "pending"),
    Order("alice", 25.0, "paid"),
    Order("alice", 15.0, "paid"),
    # bob: fewest orders (3), but the highest paid total, no refunds
    Order("bob", 500.0, "paid"),
    Order("bob", 400.0, "paid"),
    Order("bob", 15.0, "pending"),
    # carol: most refunds (2), low paid total
    Order("carol", 60.0, "paid"),
    Order("carol", 70.0, "refunded"),
    Order("carol", 55.0, "refunded"),
    Order("carol", 20.0, "pending"),
)

# By design each of the three first-hop tools below resolves to a *different*
# customer (alice / bob / carol), and every (second-hop tool, customer) pair
# produces a numerically distinct value. That makes both agent decisions
# actually consequential: picking the wrong tool at either hop changes the
# final answer, instead of silently landing on the same number anyway.

CUSTOMERS: tuple[str, ...] = ("alice", "bob", "carol")


# ---- first-hop tools: identify a customer ------------------------------

def most_frequent_customer() -> str:
    """Customer with the most orders (ties broken alphabetically)."""
    counts = {c: 0 for c in CUSTOMERS}
    for o in ORDERS:
        counts[o.customer] += 1
    return max(CUSTOMERS, key=lambda c: (counts[c], c))


def highest_paying_customer() -> str:
    """Customer with the highest total of *paid* orders."""
    totals = {c: 0.0 for c in CUSTOMERS}
    for o in ORDERS:
        if o.status == "paid":
            totals[o.customer] += o.amount
    return max(CUSTOMERS, key=lambda c: (totals[c], c))


def most_refunded_customer() -> str:
    """Customer with the most *refunded* orders."""
    counts = {c: 0 for c in CUSTOMERS}
    for o in ORDERS:
        if o.status == "refunded":
            counts[o.customer] += 1
    return max(CUSTOMERS, key=lambda c: (counts[c], c))


FIRST_HOP_TOOLS = (most_frequent_customer, highest_paying_customer, most_refunded_customer)
FIRST_HOP_NAMES = ("most_frequent_customer", "highest_paying_customer", "most_refunded_customer")


# ---- second-hop tools: aggregate for a resolved customer ----------------

def total_paid(customer: str) -> float:
    return sum(o.amount for o in ORDERS if o.customer == customer and o.status == "paid")


def total_pending(customer: str) -> float:
    return sum(o.amount for o in ORDERS if o.customer == customer and o.status == "pending")


def order_count(customer: str) -> float:
    return float(sum(1 for o in ORDERS if o.customer == customer))


SECOND_HOP_TOOLS = (total_paid, total_pending, order_count)
SECOND_HOP_NAMES = ("total_paid", "total_pending", "order_count")

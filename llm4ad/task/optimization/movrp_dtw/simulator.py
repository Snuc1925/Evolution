"""
simulator.py
============
Pure-Python Discrete-Event Simulation for Dynamic CVRPTW.

Logic mirrors vrpr/src/sim/mod.rs but is implemented in Python so that
LLM-generated route plans (static assignments) can be evaluated directly.

A "solution" in the archive is a STATIC route plan:
    routes: List[List[int]]   — routes[v] = ordered list of customer indices
                                 (0-indexed, depot excluded) for vehicle v.

The simulation evaluates this static plan against the DYNAMIC constraints
(customers arrive at their `arrival_time`, vehicles must respect time windows
[open, close]). If a vehicle arrives after `close`, the delivery fails.

Objectives (both normalised to [0, 1], same logic as VRPR):
    e1 = total_distance / max_possible_distance   (minimise)
    e2 = num_failed / num_customers               (minimise)

Reference point for Hypervolume: [1.1, 1.1]
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from .get_instance import ProblemInstance

__all__ = [
    "simulate_routes",
    "random_vrp_solution",
    "check_constraint",
    "dominates",
    "equal_objectives",
]

# ─────────────────────────────────────────────────────────────────────────────
# Core simulation
# ─────────────────────────────────────────────────────────────────────────────

def simulate_routes(
    routes: List[List[int]],
    problem: ProblemInstance,
) -> Tuple[float, float]:
    """Run a static VRP route plan against the dynamic problem instance.

    Parameters
    ----------
    routes:
        routes[v] = ordered list of customer indices (0-indexed) for vehicle v.
        Customers not listed in any route are automatically counted as failed.
    problem:
        A ProblemInstance with depot, customers, speed, capacity, etc.

    Returns
    -------
    (e1, e2) — both normalised to [0, 1]:
        e1 = total_distance / max_possible_distance
        e2 = num_failed / num_customers
    """
    depot = problem.depot
    customers = problem.customers
    speed = problem.truck_speed
    capacity = problem.truck_capacity

    total_distance: float = 0.0
    failed_set: set[int] = set()

    # Customers that appear in any route
    routed_set: set[int] = set()

    for route in routes:
        if not route:
            continue

        cur_x, cur_y = depot.x, depot.y
        cur_time: float = 0.0
        remaining_cap: float = capacity

        for c_idx in route:
            if c_idx in routed_set:
                # Duplicate — skip (shouldn't happen with valid solutions)
                continue
            routed_set.add(c_idx)

            c = customers[c_idx]

            # ── Capacity refill: return to depot if needed ──────────────────
            if c.demand > remaining_cap:
                dist_to_depot = _dist(cur_x, cur_y, depot.x, depot.y)
                total_distance += dist_to_depot
                travel_to_depot = dist_to_depot / speed
                cur_time += travel_to_depot
                # Wait for depot to open if needed
                cur_time = max(cur_time, depot.open)
                cur_x, cur_y = depot.x, depot.y
                remaining_cap = capacity

            # ── Travel to customer ──────────────────────────────────────────
            dist_to_c = _dist(cur_x, cur_y, c.x, c.y)
            total_distance += dist_to_c
            arrive_time = cur_time + dist_to_c / speed

            # Can only start service AFTER order arrives AND window opens
            serve_start = max(arrive_time, c.open, c.arrival_time)

            # Hard deadline check
            if serve_start > c.close:
                failed_set.add(c_idx)
                # Vehicle still moves to this location (committed route step)
                cur_x, cur_y = c.x, c.y
                cur_time = arrive_time  # no service performed, no waiting counted
                continue

            # ── Serve customer ──────────────────────────────────────────────
            cur_time = serve_start + c.service_time
            cur_x, cur_y = c.x, c.y
            remaining_cap -= c.demand

        # ── Return to depot after finishing route ───────────────────────────
        dist_back = _dist(cur_x, cur_y, depot.x, depot.y)
        total_distance += dist_back

    # Customers not in any route are automatically failed
    not_routed = set(range(problem.num_customers)) - routed_set
    num_failed = len(failed_set) + len(not_routed)

    # ── Normalise ───────────────────────────────────────────────────────────
    max_dist = problem.max_possible_distance()
    e1 = total_distance / max_dist if max_dist > 0 else 1.0
    e2 = num_failed / problem.num_customers if problem.num_customers > 0 else 0.0

    # Clip to [0, 1] to avoid numerical surprises
    e1 = min(e1, 1.0)
    e2 = min(e2, 1.0)

    return e1, e2


# ─────────────────────────────────────────────────────────────────────────────
# Solution utilities
# ─────────────────────────────────────────────────────────────────────────────

def random_vrp_solution(problem: ProblemInstance) -> List[List[int]]:
    """Generate a random, capacity-feasible VRP solution.

    Strategy: shuffle customers and greedily insert into a random available
    vehicle. Customers that cannot fit in any vehicle remain unassigned (they
    will be counted as failed during simulation, which is intentional — we
    want the archive to start with diverse, imperfect solutions).
    """
    indices = list(range(problem.num_customers))
    random.shuffle(indices)

    routes: List[List[int]] = [[] for _ in range(problem.num_trucks)]
    loads: List[float] = [0.0] * problem.num_trucks

    for c_idx in indices:
        demand = problem.customers[c_idx].demand
        # Find vehicles with enough remaining capacity (randomise order)
        eligible = [v for v in range(problem.num_trucks)
                    if loads[v] + demand <= problem.truck_capacity]
        if eligible:
            v = random.choice(eligible)
            routes[v].append(c_idx)
            loads[v] += demand
        # else: customer left unrouted → fails in simulation

    return routes


def check_constraint(
    routes: List[List[int]],
    problem: ProblemInstance,
) -> bool:
    """Return True iff `routes` is a valid VRP solution.

    Validity rules:
    - All customer indices are in [0, num_customers).
    - No customer appears more than once across all routes.
    - Each route's total demand does not exceed truck capacity.
    - Number of non-empty routes ≤ num_trucks.
    """
    if len(routes) > problem.num_trucks:
        return False

    all_served: List[int] = [c for route in routes for c in route]

    # No duplicates
    if len(all_served) != len(set(all_served)):
        return False

    # Valid indices
    if not all(0 <= c < problem.num_customers for c in all_served):
        return False

    # Capacity
    for route in routes:
        load = sum(problem.customers[c].demand for c in route)
        if load > problem.truck_capacity:
            return False

    return True


# ─────────────────────────────────────────────────────────────────────────────
# Dominance helpers
# ─────────────────────────────────────────────────────────────────────────────

def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b`.

    Both objectives are minimised. `a` dominates `b` when `a` is at least as
    good on every objective and strictly better on at least one.
    """
    return (
        a[0] <= b[0] and a[1] <= b[1]
        and (a[0] < b[0] or a[1] < b[1])
    )


def equal_objectives(
    a: Tuple[float, float],
    b: Tuple[float, float],
    tol: float = 1e-9,
) -> bool:
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


# ─────────────────────────────────────────────────────────────────────────────
# Internal helper
# ─────────────────────────────────────────────────────────────────────────────

def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x1 - x2, y1 - y2
    return math.sqrt(dx * dx + dy * dy)

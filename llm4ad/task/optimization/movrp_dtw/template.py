
template_program = '''
import random
from typing import List, Tuple


def select_neighbor(
    archive: List[Tuple[List[List[int]], Tuple[float, float]]],
    problem: dict,
) -> List[List[int]]:
    """
    Select a promising VRP solution from the archive and generate a neighbor.

    Args:
        archive:
            List of (routes, objectives) pairs maintained as a Pareto archive.
            - routes: List[List[int]]
                routes[v] = ordered list of customer indices (0-indexed,
                depot excluded) assigned to vehicle v.
            - objectives: Tuple[float, float] = (e1, e2) where:
                e1 = normalised total travel distance  (minimise, in [0, 1])
                e2 = fail rate = num_failed / num_customers  (minimise, in [0, 1])

        problem: dict with keys:
            "num_customers"  : int   — total number of customers
            "num_vehicles"   : int   — number of trucks available
            "capacity"       : float — truck load capacity
            "speed"          : float — truck speed (distance per time unit)
            "depot_close"    : float — end of planning horizon
            "depot"          : Tuple[float, float] — depot (x, y)
            "coords"         : List[Tuple[float, float]] — customer (x, y), 0-indexed
            "demands"        : List[float]  — customer demand values
            "time_windows"   : List[Tuple[float, float]] — (open, close) per customer
            "arrival_times"  : List[float]  — dynamic order arrival time per customer
            "service_times"  : List[float]  — service duration per customer
            "max_distance"   : float — normalisation constant for e1

    Returns:
        A new VRP solution as List[List[int]] with len == num_vehicles.
        - Must have exactly `num_vehicles` route lists (some may be empty).
        - Each customer index must appear at most once across all routes.
        - Each route must respect the truck capacity constraint.

    Conflict between objectives:
        - e1 (distance): shorter total travel  → better.
        - e2 (fail rate): fewer customers missed → better.
        A very short route may skip hard-to-reach customers (bad e2).
        A route covering all customers may travel much further (bad e1).
        Smart operators should navigate this trade-off.
    """
    # ── Default baseline: pick a random archive entry and apply a random
    # customer relocation (move one customer from one vehicle to another). ──

    base_routes, _ = archive[random.randint(0, len(archive) - 1)]
    n_vehicles = problem["num_vehicles"]

    # Deep copy to avoid mutating archive
    new_routes: List[List[int]] = [list(r) for r in base_routes]
    # Pad to exactly num_vehicles routes
    while len(new_routes) < n_vehicles:
        new_routes.append([])

    # Collect all customers that appear in at least one route
    all_routed = [(v, i) for v, route in enumerate(new_routes)
                  for i in range(len(route))]

    if not all_routed:
        return new_routes

    # Pick a random customer to relocate
    v_src, pos_src = random.choice(all_routed)
    customer = new_routes[v_src][pos_src]
    demand = problem["demands"][customer]

    # Remove from source route
    new_routes[v_src] = new_routes[v_src][:pos_src] + new_routes[v_src][pos_src + 1:]

    # Find eligible destination vehicles (capacity must allow)
    capacity = problem["capacity"]
    eligible = [
        v for v in range(n_vehicles)
        if v != v_src or True  # can also reinsert into same vehicle at different pos
        if sum(problem["demands"][c] for c in new_routes[v]) + demand <= capacity
    ]

    if eligible:
        v_dst = random.choice(eligible)
        insert_pos = random.randint(0, len(new_routes[v_dst]))
        new_routes[v_dst] = (
            new_routes[v_dst][:insert_pos]
            + [customer]
            + new_routes[v_dst][insert_pos:]
        )
    else:
        # No room anywhere: put customer back in original position
        new_routes[v_src] = (
            new_routes[v_src][:pos_src]
            + [customer]
            + new_routes[v_src][pos_src:]
        )

    return new_routes
'''

task_description = (
    "You are solving a Multi-Objective Capacitated Vehicle Routing Problem with "
    "Dynamic Time Windows (MO-CVRP-DTW). "
    ""
    "Problem setup: "
    "A depot dispatches a fleet of trucks to serve N customers. "
    "Each customer has: 2-D coordinates, a demand, a time window [open, close], "
    "a service time, and a dynamic arrival time (the moment the order appears "
    "in the system). Trucks have a fixed speed and a load capacity. "
    ""
    "Solution representation: "
    "A solution is a list of routes — one per vehicle. Each route is an ordered "
    "list of customer indices (0-indexed, depot excluded). The depot is visited "
    "at the start and end of every route, and also whenever a truck needs to "
    "reload (demand exceeded). A customer is 'failed' if the truck arrives after "
    "the customer's close time, or if no truck is assigned to serve them. "
    ""
    "Two CONFLICTING objectives are minimised simultaneously: "
    "(1) e1 = normalised total travel distance "
    "    = total_distance / (speed * depot_close_time * num_vehicles). "
    "    Range [0, 1]; lower is better. "
    "(2) e2 = fail rate = num_failed_customers / num_customers. "
    "    Range [0, 1]; lower is better. "
    ""
    "Conflict: covering more customers (low e2) requires vehicles to travel "
    "further (high e1). Serving only nearby, easy-to-reach customers keeps "
    "distance low (low e1) but abandons hard-to-reach ones (high e2). "
    "The dynamic aspect (orders arrive at different times) adds urgency: "
    "a vehicle that arrives before a customer's order time must wait, "
    "wasting time that could reduce distance. "
    ""
    "Your task: "
    "Given an archive of (routes, (e1, e2)) pairs representing the current "
    "Pareto front, design a heuristic function `select_neighbor` that: "
    "1. Selects a promising base solution from the archive. "
    "2. Applies a VRP-specific local search operator to generate a neighbor. "
    "   Examples of operators: customer relocation (move one customer to another "
    "   vehicle or position), 2-opt within a route, Or-opt (move a chain of "
    "   customers), cross-route swap (exchange customers between two vehicles), "
    "   route merge/split. "
    "3. Returns a valid solution (capacity respected, no duplicates, "
    "   exactly num_vehicles route lists). "
    ""
    "The template uses a simple random customer relocation as a baseline. "
    "Go beyond this: use time-window information, distance, demand, and "
    "archive objective values to guide smarter moves that push the Pareto "
    "front closer to the origin on both objectives."
)

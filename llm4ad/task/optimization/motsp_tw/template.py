
template_program = '''
import numpy as np
from typing import List, Tuple
import random


def select_neighbor(
    archive: List[Tuple[np.ndarray, Tuple[float, float]]],
    coords: np.ndarray,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    distance_matrix: np.ndarray,
    travel_time_matrix: np.ndarray
) -> np.ndarray:
    """
    Select a promising solution from the archive and generate a neighbor solution.

    Args:
        archive: List of (solution, objectives) pairs.
                 Each solution is a 1-D numpy array of node indices (a permutation).
                 Each objectives is a tuple (e1, e2) where:
                   e1 = total_travel_distance + late_penalty  (minimise)
                   e2 = total_waiting_time                    (minimise)
        coords: (N, 2) node coordinates.
        time_windows: (N, 2) array of [earliest, latest] arrival times per node.
        service_times: (N,) service duration at each node.
        distance_matrix: (N, N) pairwise Euclidean distances.
        travel_time_matrix: (N, N) pairwise travel times (= distances here).

    Returns:
        A new neighbor solution as a 1-D numpy array (valid permutation of 0..N-1).

    Note on the conflict between objectives:
        - A shorter tour arrives early at many nodes  → high waiting time (bad e2)
          but low travel distance (good e1).
        - A longer detour can be timed to hit windows → low waiting time (good e2)
          but high travel distance (bad e1).
        Operators that account for time-window timing can navigate this trade-off.
    """
    # Pick a random solution from the archive as the base
    base_solution = archive[random.randint(0, len(archive) - 1)][0].copy()
    n = len(base_solution)

    # Apply a random 2-opt move
    i, j = sorted(random.sample(range(n), 2))
    new_solution = base_solution.copy()
    new_solution[i:j + 1] = base_solution[i:j + 1][::-1]

    return new_solution
'''

task_description = (
    'You are solving a Multi-Objective Traveling Salesman Problem with Time Windows '
    '(MOTSP-TW). Each node has 2D coordinates, a time window [a_i, b_i] '
    '(earliest and latest arrival), and a service time s_i. '
    'The tour must visit every node exactly once. '
    ''
    'Two CONFLICTING objectives are minimised simultaneously: '
    '(1) e1 = total travel distance + late-arrival penalty '
    '    (penalty_i = max(0, arrival_i - b_i) for arriving after the window closes). '
    '(2) e2 = total waiting time = sum of max(0, a_i - arrival_i) '
    '    (time spent waiting for the window to open when arriving early). '
    ''
    'These objectives conflict: a shorter (distance-optimal) tour tends to '
    'arrive early at many nodes, accumulating waiting time (high e2). '
    'Taking longer detours timed to hit windows reduces waiting (low e2) '
    'but increases travel distance (high e1). '
    'Time windows are tight (slack ≈ 0.2–0.6 time units), so almost every '
    'tour involves a trade-off between waiting early vs arriving late. '
    ''
    'Given an archive of (solution, (e1, e2)) pairs, design a heuristic '
    'function named \'select_neighbor\' that selects one solution from the '
    'archive and applies a local search operator to generate a neighbor. '
    'The template uses a basic 2-opt reversal as a starting point. '
    'Go beyond this baseline: exploit time-window information '
    '(e.g., time slack, waiting slack, node criticality, or targeted '
    'insertion) to produce moves that explore the distance-vs-waiting '
    'trade-off. The function must return a valid permutation.'
)
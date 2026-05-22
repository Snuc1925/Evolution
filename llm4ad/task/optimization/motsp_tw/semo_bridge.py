"""
semo_bridge.py
==============
Python ctypes wrapper around the C++ shared library ``libsemo.so``.

Exposed API
-----------
cpp_tour_cost(tour, dist_matrix, travel_matrix, time_windows, service_times,
              penalty_weight=1.0) -> (float, float)
    Returns (e1=distance+late_penalty, e2=total_waiting_time).

cpp_dominates(a, b) -> bool
    True if objective tuple a Pareto-dominates b (minimisation).

cpp_equal_objectives(a, b) -> bool
    True if two objective tuples are numerically equal (within 1e-10).

_CPP_AVAILABLE : bool
    False if libsemo.so could not be loaded (falls back to pure Python).
"""

from __future__ import annotations

import ctypes
import os
import numpy as np

# --------------------------------------------------------------------------- #
# Load the shared library                                                       #
# --------------------------------------------------------------------------- #

_LIB_PATH = os.path.join(os.path.dirname(__file__), "semo_cpp", "libsemo.so")

try:
    _lib = ctypes.CDLL(_LIB_PATH)

    # -- tour_cost -----------------------------------------------------------
    _lib.tour_cost.restype = None
    _lib.tour_cost.argtypes = [
        ctypes.POINTER(ctypes.c_int),    # tour[n]
        ctypes.c_int,                     # n
        ctypes.POINTER(ctypes.c_double),  # dist_matrix[n*n]
        ctypes.POINTER(ctypes.c_double),  # travel_matrix[n*n]
        ctypes.POINTER(ctypes.c_double),  # time_windows[n*2]
        ctypes.POINTER(ctypes.c_double),  # service_times[n]
        ctypes.c_double,                  # penalty_weight
        ctypes.POINTER(ctypes.c_double),  # out_distance
        ctypes.POINTER(ctypes.c_double),  # out_waiting_time
    ]

    # -- dominates -----------------------------------------------------------
    _lib.dominates.restype = ctypes.c_int
    _lib.dominates.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # a[n_obj]
        ctypes.POINTER(ctypes.c_double),  # b[n_obj]
        ctypes.c_int,                     # n_obj
    ]

    # -- equal_objectives ----------------------------------------------------
    _lib.equal_objectives.restype = ctypes.c_int
    _lib.equal_objectives.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]

    _CPP_AVAILABLE = True

except OSError as _e:
    import warnings
    warnings.warn(
        f"[semo_bridge] Could not load libsemo.so ({_e}). "
        "Falling back to pure-Python implementations.",
        RuntimeWarning,
        stacklevel=1,
    )
    _CPP_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Public helpers — use C++ if available, pure Python otherwise                 #
# --------------------------------------------------------------------------- #

# Cache for static arrays to avoid ctypes overhead in the hot loop
_array_cache = {}

def cpp_tour_cost(
    tour: np.ndarray,
    dist_matrix: np.ndarray,
    travel_matrix: np.ndarray,
    time_windows: np.ndarray,
    service_times: np.ndarray,
    penalty_weight: float = 1.0,
) -> tuple[float, float]:
    """Compute MOTSP-TW objectives via C++."""
    if _CPP_AVAILABLE:
        n = len(tour)
        
        # Fast path for tour array
        if not tour.flags['C_CONTIGUOUS'] or tour.dtype != np.int32:
            tour = np.ascontiguousarray(tour, dtype=np.int32)
        tour_ptr = tour.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        
        # Cache static arrays using their memory addresses
        dist_id = id(dist_matrix)
        if dist_id not in _array_cache:
            _array_cache[dist_id] = {
                'dist': np.ascontiguousarray(dist_matrix, dtype=np.float64).ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                'trav': np.ascontiguousarray(travel_matrix, dtype=np.float64).ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                'tw': np.ascontiguousarray(time_windows, dtype=np.float64).ravel().ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                'st': np.ascontiguousarray(service_times, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            }
        
        c = _array_cache[dist_id]
        
        out_dist = ctypes.c_double(0.0)
        out_wait = ctypes.c_double(0.0)

        _lib.tour_cost(
            tour_ptr,
            ctypes.c_int(n),
            c['dist'],
            c['trav'],
            c['tw'],
            c['st'],
            ctypes.c_double(penalty_weight),
            ctypes.byref(out_dist),
            ctypes.byref(out_wait),
        )
        return float(out_dist.value), float(out_wait.value)
    else:
        return _py_tour_cost(tour, dist_matrix, travel_matrix,
                             time_windows, service_times, penalty_weight)


def cpp_dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Return True if objective vector *a* Pareto-dominates *b* (minimisation).
    For 2 objectives, doing this in pure Python is faster than ctypes overhead.
    """
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def cpp_equal_objectives(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Return True if two objective tuples are numerically identical."""
    return abs(a[0] - b[0]) < 1e-10 and abs(a[1] - b[1]) < 1e-10


# --------------------------------------------------------------------------- #
# Pure-Python fallbacks (used when libsemo.so is absent)                       #
# --------------------------------------------------------------------------- #

def _py_tour_cost(
    tour, dist_matrix, travel_matrix, time_windows, service_times, penalty_weight=1.0
) -> tuple[float, float]:
    n = len(tour)
    total_distance     = 0.0
    total_late_penalty = 0.0
    total_waiting_time = 0.0
    current_time       = 0.0

    for step in range(n):
        node = int(tour[step])
        if step > 0:
            prev = int(tour[step - 1])
            total_distance += dist_matrix[prev, node]
            current_time   += travel_matrix[prev, node]

        earliest = time_windows[node, 0]
        latest   = time_windows[node, 1]

        if current_time < earliest:
            total_waiting_time += earliest - current_time
            current_time        = earliest

        if current_time > latest:
            total_late_penalty += current_time - latest

        current_time += service_times[node]

    last  = int(tour[-1])
    first = int(tour[0])
    total_distance += dist_matrix[last, first]

    return (total_distance + penalty_weight * total_late_penalty,
            total_waiting_time)


def _py_dominates(a, b) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

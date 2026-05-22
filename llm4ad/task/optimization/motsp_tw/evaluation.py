"""
evaluation.py
=============
MOTSP-TW evaluator for the MPaGE framework.

Objectives (both minimised, intentionally conflicting):
    e1 = total travel distance + late-arrival penalty
    e2 = total waiting time  (sum of max(0, earliest_i - arrival_i))

Architecture:
    - C++ shared library (libsemo.so) handles the hot inner-loop operations:
      tour_cost() and dominates() — called via semo_bridge.py (ctypes).
    - Each SEMO run (2000 iterations) uses these C++ primitives but calls the
      LLM-generated Python ``select_neighbor`` function on every iteration.
    - All n_instance SEMO runs execute in PARALLEL using
      concurrent.futures.ProcessPoolExecutor.  Each worker re-execs the
      program_str so the Python heuristic is available without pickling a
      live function object.

Logging:
    Uses MPaGE.Evaluator (per-heuristic events) and MPaGE.SEMO
    (per-instance/iteration events) from llm4ad.tools.mpg_logger.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import random
import time
import logging
from typing import Any

import numpy as np
from pymoo.indicators.hv import HV

from llm4ad.base import Evaluation
from llm4ad.task.optimization.motsp_tw.get_instance import GetData
from llm4ad.task.optimization.motsp_tw.template import template_program, task_description
from llm4ad.task.optimization.motsp_tw.semo_bridge import (
    cpp_tour_cost, cpp_dominates, cpp_equal_objectives, _CPP_AVAILABLE,
)
try:
    from llm4ad.utils.ui_events import emit_event
except ImportError:
    def emit_event(*args, **kwargs): pass

__all__ = ['BIMOTSPTWEvaluation']

# --------------------------------------------------------------------------- #
# Constants                                                                     #
# --------------------------------------------------------------------------- #

LATE_PENALTY_WEIGHT: float = 1.0   # multiplier for late arrivals on e1

# Reference point for HV indicator. Must be strictly above the worst
# observed objective values.
#   e1 (distance + penalty) ~ 150-250 for random 20 node permutations due to tight windows
#   e2 (waiting time)       ~ 5-15
_DEFAULT_REF_POINT = np.array([500.0, 50.0])


# --------------------------------------------------------------------------- #
# Pure-Python fallback helpers (used if libsemo.so is absent)                  #
# --------------------------------------------------------------------------- #

def _py_tour_cost(tour, dist_matrix, travel_matrix, time_windows, service_times):
    """Fallback pure-Python tour cost.  Returns (e1, e2)."""
    return cpp_tour_cost(tour, dist_matrix, travel_matrix,
                         time_windows, service_times, LATE_PENALTY_WEIGHT)


def random_solution(problem_size: int) -> np.ndarray:
    sol = list(range(problem_size))
    random.shuffle(sol)
    return np.array(sol, dtype=np.int32)


def check_constraint(solution: np.ndarray, problem_size: int) -> bool:
    sol = list(solution)
    if len(sol) != problem_size:
        return False
    if len(set(sol)) != problem_size:
        return False
    if not all(0 <= x < problem_size for x in sol):
        return False
    return True


# --------------------------------------------------------------------------- #
# Worker function — runs in a separate process for each instance               #
# --------------------------------------------------------------------------- #

def _semo_worker(args: tuple) -> tuple[float, float]:
    """Evaluate one instance using the SEMO loop.

    This function is designed to be dispatched to a ProcessPoolExecutor.
    It receives ``program_str`` (picklable) and re-execs it locally to
    obtain the ``select_neighbor`` callable — avoiding the need to pickle
    a live function object.

    Returns
    -------
    (neg_hypervolume, elapsed_seconds) for this instance.
    """
    (
        program_str,
        function_name,
        instance_tuple,
        problem_size,
        max_semo_iterations,
        ref_point,
        inst_idx,
        n_instance,
    ) = args

    # ── Rebuild the heuristic callable in this process ──────────────────────
    ns: dict = {}
    exec(program_str, ns)  # noqa: S102
    eva = ns[function_name]

    coords, time_windows, service_times, dist_matrix, travel_matrix = instance_tuple

    # ── Logger (child process — separate handlers not inherited) ─────────────
    semo_log = logging.getLogger("MPaGE.SEMO")

    semo_log.info(
        f"[INST {inst_idx + 1}/{n_instance}] SEMO start | "
        f"problem_size={problem_size} | max_iter={max_semo_iterations} | "
        f"cpp_backend={_CPP_AVAILABLE}"
    )

    start = time.time()

    # ── Initialise archive with 100 random solutions ─────────────────────────
    init_sols = [random_solution(problem_size) for _ in range(100)]
    archive = [
        (s, cpp_tour_cost(s, dist_matrix, travel_matrix,
                          time_windows, service_times, LATE_PENALTY_WEIGHT))
        for s in init_sols
    ]

    # ── SEMO main loop ────────────────────────────────────────────────────────
    error_count = 0
    for i in range(max_semo_iterations):
        try:
            s_prime = eva(archive, coords, time_windows, service_times,
                          dist_matrix, travel_matrix)
        except Exception as e:
            error_count += 1
            if error_count == 1:
                semo_log.error(f"[INST {inst_idx + 1}/{n_instance}] Heuristic crashed on iter {i}: {repr(e)}")
            continue

        if not check_constraint(s_prime, problem_size):
            continue

        f_prime = cpp_tour_cost(
            s_prime, dist_matrix, travel_matrix,
            time_windows, service_times, LATE_PENALTY_WEIGHT,
        )

        # Accept only if not dominated by — and not equal to — any existing entry
        dominated_or_dup = any(
            cpp_dominates(f_a, f_prime) or cpp_equal_objectives(f_a, f_prime)
            for _, f_a in archive
        )
        if not dominated_or_dup:
            # Remove archive members now dominated by the new solution
            archive = [
                (a, f_a) for a, f_a in archive
                if not cpp_dominates(f_prime, f_a)
            ]
            archive.append((s_prime, f_prime))

        # Emit start immediately so UI sees thread is running
        if i == 0:
            emit_event("semo_progress", {
                "thread_id": inst_idx,
                "iter": 0,
                "max_iter": max_semo_iterations,
                "archive_size": len(archive),
                "error": False,
                "done": False
            })
        
        # Checkpoint logging every 100 iterations
        if (i + 1) % 100 == 0:
            semo_log.debug(
                f"[INST {inst_idx + 1}/{n_instance}] "
                f"iter={i + 1}/{max_semo_iterations} | "
                f"archive_size={len(archive)}"
            )
            emit_event("semo_progress", {
                "thread_id": inst_idx,
                "iter": i + 1,
                "max_iter": max_semo_iterations,
                "archive_size": len(archive),
                "error": False,
                "done": False
            })

    elapsed = time.time() - start
    
    if error_count == max_semo_iterations:
        emit_event("semo_progress", {"thread_id": inst_idx, "iter": max_semo_iterations, "max_iter": max_semo_iterations, "error": True, "done": False})
        raise RuntimeError(f"Heuristic crashed on all {max_semo_iterations} iterations! It is completely broken.")

    # ── Compute hypervolume ──────────────────────────────────────────────────
    objs      = np.array([obj for _, obj in archive])
    hv_val    = HV(ref_point=ref_point)(objs)
    neg_hv    = -hv_val

    semo_log.info(
        f"[INST {inst_idx + 1}/{n_instance}] SEMO done | "
        f"archive_size={len(archive)} | HV={hv_val:.4f} | errors={error_count} | elapsed={elapsed:.2f}s"
    )
    emit_event("semo_progress", {
        "thread_id": inst_idx,
        "iter": max_semo_iterations,
        "max_iter": max_semo_iterations,
        "error": False,
        "done": True
    })
    return neg_hv, elapsed


# --------------------------------------------------------------------------- #
# Main evaluation entry point                                                   #
# --------------------------------------------------------------------------- #

def evaluate(
    instance_data: list,
    n_instance: int,
    problem_size: int,
    ref_point: np.ndarray,
    program_str: str,
    function_name: str,
    max_semo_iterations: int = 2000,
    max_parallel_instances: int | None = None,
) -> tuple[float, float]:
    """Run SEMO on all instances (in parallel) and return meta-objectives.

    Parameters
    ----------
    instance_data:
        List of (coords, time_windows, service_times, dist_matrix, travel_matrix).
    n_instance:
        Number of instances to evaluate.
    problem_size:
        Number of nodes per instance.
    ref_point:
        HV reference point (must dominate all expected objective vectors).
    program_str:
        The full Python source code string of the heuristic program.
    function_name:
        Name of the ``select_neighbor`` function inside ``program_str``.
    max_semo_iterations:
        Number of SEMO iterations per instance.
    max_parallel_instances:
        Maximum number of instances to evaluate simultaneously.
        Defaults to ``n_instance`` (all at once, subject to available CPUs).

    Returns
    -------
    (mean_neg_hv, mean_elapsed)
        Meta-objective 1: mean negative hypervolume across instances.
        Meta-objective 2: mean wall-clock time (seconds) per instance.
    """
    eval_log  = logging.getLogger("MPaGE.Evaluator")
    n_workers = max_parallel_instances if max_parallel_instances else n_instance

    eval_log.info(
        f"[EVAL] Evaluating heuristic on {n_instance} instances | "
        f"parallel_workers={n_workers} | "
        f"semo_iter={max_semo_iterations} | "
        f"cpp_backend={_CPP_AVAILABLE}"
    )

    worker_args = [
        (
            program_str,
            function_name,
            instance_data[idx],
            problem_size,
            max_semo_iterations,
            ref_point,
            idx,
            n_instance,
        )
        for idx in range(n_instance)
    ]

    obj_1 = np.ones(n_instance)
    obj_2 = np.ones(n_instance)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_semo_worker, a): i for i, a in enumerate(worker_args)}
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                neg_hv, elapsed = future.result()
                obj_1[idx] = neg_hv
                obj_2[idx] = elapsed
                eval_log.info(
                    f"[EVAL] Instance {idx + 1}/{n_instance} complete | "
                    f"neg_HV={neg_hv:.4f} | elapsed={elapsed:.2f}s"
                )
            except Exception as exc:
                eval_log.error(
                    f"[EVAL] Instance {idx + 1}/{n_instance} FAILED: {exc}"
                )

    mean_neg_hv = float(np.mean(obj_1))
    mean_elapsed = float(np.mean(obj_2))

    eval_log.info(
        f"[EVAL] All instances done | "
        f"mean_neg_HV={mean_neg_hv:.4f} | mean_elapsed={mean_elapsed:.2f}s"
    )
    
    
    return mean_neg_hv, mean_elapsed


# --------------------------------------------------------------------------- #
# Evaluation class                                                              #
# --------------------------------------------------------------------------- #

class BIMOTSPTWEvaluation(Evaluation):
    """Evaluator for the Multi-Objective TSP with Time Windows (MOTSP-TW).

    Objectives
    ----------
    e1 : total travel distance + late-arrival penalty   (conflicting ↔ e2)
    e2 : total waiting time                             (conflicting ↔ e1)

    A shorter tour arrives early → more waiting (bad e2, good e1).
    Longer detours timed to windows → less waiting (good e2, bad e1).
    """

    def __init__(
        self,
        n_instance: int = 8,
        problem_size: int = 25,
        n_semo_iter: int = 2000,
        max_parallel_instances: int | None = None,
        ref_point: np.ndarray | None = None,
        **kwargs,
    ):
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=kwargs.pop("timeout_seconds", 300),
        )

        self.n_instance              = n_instance
        self.problem_size            = problem_size
        self.max_semo_iterations     = n_semo_iter
        self.max_parallel_instances  = max_parallel_instances  # None = all at once
        self.ref_point               = ref_point if ref_point is not None else _DEFAULT_REF_POINT.copy()

        get_data       = GetData(self.n_instance, self.problem_size)
        self._datasets = get_data.generate_instances()

        eval_log = logging.getLogger("MPaGE.Evaluator")
        eval_log.info(
            f"BIMOTSPTWEvaluation ready | "
            f"n_instance={n_instance} | problem_size={problem_size} | "
            f"n_semo_iter={n_semo_iter} | "
            f"max_parallel_instances={max_parallel_instances} | "
            f"ref_point={self.ref_point.tolist()} | "
            f"cpp_backend={_CPP_AVAILABLE}"
        )

    def evaluate_program(self, program_str: str, callable_func: Any):
        """Called by SecureEvaluator with the compiled program string and callable.

        We pass ``program_str`` (not ``callable_func``) to the parallel workers
        so each worker process can re-exec the code independently — avoiding
        the need to pickle a dynamically created function object.
        """
        # Extract the function name from the template function signature
        from llm4ad.base import TextFunctionProgramConverter
        try:
            function_name = TextFunctionProgramConverter.text_to_function(program_str).name
        except Exception:
            function_name = "select_neighbor"   # safe default

        return evaluate(
            self._datasets,
            self.n_instance,
            self.problem_size,
            self.ref_point,
            program_str,
            function_name,
            self.max_semo_iterations,
            self.max_parallel_instances,
        )
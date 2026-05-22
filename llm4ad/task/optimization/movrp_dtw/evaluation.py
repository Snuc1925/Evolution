"""
evaluation.py
=============
MO-CVRP-DTW evaluator for the MPaGE framework.

Objectives (both minimised, intentionally conflicting):
    e1 = normalised total travel distance  ∈ [0, 1]
         = total_distance / (speed * depot_close * num_trucks)
    e2 = fail rate = num_failed / num_customers  ∈ [0, 1]

Architecture:
    - Each SEMO run iterates on a single problem instance (one CSV file).
    - Archive stores (routes, (e1, e2)) pairs forming the Pareto front.
    - The LLM-generated `select_neighbor` selects from the archive and
      applies VRP-specific local search to produce a new candidate solution.
    - All instances are evaluated in PARALLEL via ThreadPoolExecutor.

Metrics returned (for MPaGE to optimise):
    score[0] = mean negative HV across all instances  (minimise → maximise HV)
    score[1] = std HV across all instances            (minimise → generalises well)

Reference point: [1.1, 1.1]  (just above the [0,1]×[0,1] objective space)
"""

from __future__ import annotations

import concurrent.futures
import logging
import random
import time
from typing import Any, List, Tuple

import numpy as np
from pymoo.indicators.hv import HV

from llm4ad.base import Evaluation
from llm4ad.task.optimization.movrp_dtw.get_instance import GetData, ProblemInstance
from llm4ad.task.optimization.movrp_dtw.template import template_program, task_description
from llm4ad.task.optimization.movrp_dtw.simulator import (
    simulate_routes,
    random_vrp_solution,
    check_constraint,
    dominates,
    equal_objectives,
)

try:
    from llm4ad.utils.ui_events import emit_event
except ImportError:
    def emit_event(*args, **kwargs): pass

__all__ = ["BIMOVRPDTWEvaluation"]

# ── Default reference point ──────────────────────────────────────────────────
# Both objectives are normalised to [0, 1]; ref must be strictly above worst case.
_DEFAULT_REF_POINT = np.array([1.1, 1.1])

# ── Number of random solutions in the initial archive ───────────────────────
_INIT_ARCHIVE_SIZE = 50


# ─────────────────────────────────────────────────────────────────────────────
# Worker: runs the SEMO loop on ONE problem instance
# ─────────────────────────────────────────────────────────────────────────────

def _semo_worker(args: tuple) -> Tuple[float, float, float]:
    """Evaluate one problem instance using the SEMO loop.

    Dispatched to a ThreadPoolExecutor.  The program string is re-exec'd
    inside the worker to avoid pickling a live function.

    Returns
    -------
    (neg_hv, hv_val, elapsed_seconds)
        neg_hv  — negative hypervolume for this instance (to be averaged)
        hv_val  — raw HV value (collected by caller for std logging)
        elapsed — wall-clock time in seconds (used as second meta-objective)
    """
    (
        program_str,
        function_name,
        problem,          # ProblemInstance
        max_iterations,
        ref_point,
        inst_idx,
        n_instances,
    ) = args

    # ── Rebuild the heuristic callable in this thread ────────────────────────
    import math
    import random
    ns: dict = {
        "math": math,
        "random": random,
        "np": np,
        "List": List,
        "Tuple": Tuple,
        "Any": Any,
    }
    exec(program_str, ns)  # noqa: S102
    select_neighbor = ns[function_name]

    problem_dict = problem.to_dict()
    semo_log = logging.getLogger("MPaGE.SEMO")

    semo_log.info(
        f"[INST {inst_idx + 1}/{n_instances}] SEMO start | "
        f"file={problem.name} | customers={problem.num_customers} | "
        f"iter={max_iterations}"
    )

    start = time.time()

    # ── Initialise archive with random feasible solutions ────────────────────
    archive: List[Tuple[List[List[int]], Tuple[float, float]]] = []
    for _ in range(_INIT_ARCHIVE_SIZE):
        routes = random_vrp_solution(problem)
        obj = simulate_routes(routes, problem)
        # Add to archive (simple dominance filter)
        dominated = any(
            dominates(f_a, obj) or equal_objectives(f_a, obj)
            for _, f_a in archive
        )
        if not dominated:
            archive = [
                (a, f_a) for a, f_a in archive if not dominates(obj, f_a)
            ]
            archive.append((routes, obj))

    # ── SEMO main loop ────────────────────────────────────────────────────────
    error_count = 0
    for i in range(max_iterations):
        try:
            new_routes = select_neighbor(archive, problem_dict)
        except Exception as e:
            error_count += 1
            if error_count == 1:
                semo_log.error(
                    f"[INST {inst_idx + 1}/{n_instances}] "
                    f"Heuristic crashed on iter {i}: {repr(e)}"
                )
            continue

        if not check_constraint(new_routes, problem):
            continue

        obj = simulate_routes(new_routes, problem)

        # Accept if not dominated and not duplicate
        dominated_or_dup = any(
            dominates(f_a, obj) or equal_objectives(f_a, obj)
            for _, f_a in archive
        )
        if not dominated_or_dup:
            archive = [
                (a, f_a) for a, f_a in archive if not dominates(obj, f_a)
            ]
            archive.append((new_routes, obj))

        if i == 0:
            emit_event("semo_progress", {
                "thread_id": inst_idx, "iter": 0,
                "max_iter": max_iterations, "archive_size": len(archive),
                "error": False, "done": False,
            })

        if (i + 1) % 100 == 0:
            semo_log.debug(
                f"[INST {inst_idx + 1}/{n_instances}] "
                f"iter={i + 1}/{max_iterations} | archive_size={len(archive)}"
            )
            emit_event("semo_progress", {
                "thread_id": inst_idx, "iter": i + 1,
                "max_iter": max_iterations, "archive_size": len(archive),
                "error": False, "done": False,
            })

    elapsed = time.time() - start

    if error_count == max_iterations:
        emit_event("semo_progress", {
            "thread_id": inst_idx, "iter": max_iterations,
            "max_iter": max_iterations, "error": True, "done": False,
        })
        raise RuntimeError(
            f"Heuristic crashed on all {max_iterations} iterations!"
        )

    # ── Compute Hypervolume ──────────────────────────────────────────────────
    objs = np.array([obj for _, obj in archive])
    hv_val = float(HV(ref_point=ref_point)(objs))

    semo_log.info(
        f"[INST {inst_idx + 1}/{n_instances}] SEMO done | "
        f"archive_size={len(archive)} | HV={hv_val:.6f} | "
        f"errors={error_count} | elapsed={elapsed:.2f}s"
    )
    emit_event("semo_progress", {
        "thread_id": inst_idx, "iter": max_iterations,
        "max_iter": max_iterations, "error": False, "done": True,
    })
    return -hv_val, hv_val, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation entry point
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    instances: List[ProblemInstance],
    ref_point: np.ndarray,
    program_str: str,
    function_name: str,
    max_semo_iterations: int = 500,
    max_parallel_instances: int | None = None,
) -> Tuple[float, float]:
    """Run SEMO on all instances in parallel and return meta-objectives.

    Parameters
    ----------
    instances:
        List of ProblemInstance loaded from CSV files.
    ref_point:
        HV reference point.
    program_str:
        Full Python source of the heuristic program (re-exec'd per worker).
    function_name:
        Name of the `select_neighbor` function inside `program_str`.
    max_semo_iterations:
        SEMO iterations per instance.
    max_parallel_instances:
        Maximum concurrent instances. Defaults to len(instances).

    Returns
    -------
    (mean_neg_hv, std_hv)
        score[0] = mean negative HV  (minimise → maximise average HV)
        score[1] = std HV across instances  (minimise → consistent performance)
    """
    eval_log = logging.getLogger("MPaGE.Evaluator")
    n = len(instances)
    n_workers = max_parallel_instances or n

    eval_log.info(
        f"[EVAL] {n} instances | parallel={n_workers} | "
        f"semo_iter={max_semo_iterations}"
    )

    worker_args = [
        (
            program_str,
            function_name,
            instances[i],
            max_semo_iterations,
            ref_point,
            i,
            n,
        )
        for i in range(n)
    ]

    neg_hvs = np.zeros(n)
    hv_vals = np.zeros(n)
    elapsed_vals = np.zeros(n)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_semo_worker, a): i for i, a in enumerate(worker_args)}
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                neg_hv, hv_val, elapsed = future.result()
                neg_hvs[idx] = neg_hv
                hv_vals[idx] = hv_val
                elapsed_vals[idx] = elapsed
                eval_log.info(
                    f"[EVAL] Instance {idx + 1}/{n} done | "
                    f"HV={hv_val:.6f} | elapsed={elapsed:.2f}s"
                )
            except Exception as exc:
                eval_log.error(f"[EVAL] Instance {idx + 1}/{n} FAILED: {exc}")
                # Penalty: keep neg_hv=0.0 (worst HV) and set elapsed to a large
                # value so (0.0, penalty) is dominated by any working heuristic.
                elapsed_vals[idx] = float(max_semo_iterations)

    mean_neg_hv = float(np.mean(neg_hvs))
    std_hv = float(np.std(hv_vals))   # logged only, not used as objective
    mean_elapsed = float(np.mean(elapsed_vals))

    eval_log.info(
        f"[EVAL] All done | "
        f"mean_HV={-mean_neg_hv:.6f} | std_HV={std_hv:.6f} | "
        f"mean_elapsed={mean_elapsed:.2f}s"
    )
    # score[0] = mean_neg_HV  (minimise → maximise average HV, same sign as MOTSP-TW)
    # score[1] = mean_elapsed (minimise → faster heuristics, same as MOTSP-TW)
    # Using elapsed instead of std_HV avoids Pareto pressure issues that freeze evolution
    return mean_neg_hv, mean_elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation class (MPaGE interface)
# ─────────────────────────────────────────────────────────────────────────────

class BIMOVRPDTWEvaluation(Evaluation):
    """Evaluator for Multi-Objective CVRP with Dynamic Time Windows.

    Objectives fed to MPaGE (both minimised) — same semantics as MOTSP-TW:
        score[0] = mean negative HV across all instances   → maximise HV
        score[1] = mean elapsed time per instance (seconds) → faster is better
    std_HV is logged for analysis but not used as an objective
    (using std_HV caused NormHV=0 stagnation by fragmenting Pareto pressure).

    Dataset: VRPR benchmark CSV files (vrpr/datasets/100/).
    Reference point: [1.1, 1.1] (objectives normalised to [0, 1]).
    """

    def __init__(
        self,
        data_dir: str,
        max_instances: int | None = None,
        file_filter: str | None = None,
        n_semo_iter: int = 500,
        max_parallel_instances: int | None = None,
        ref_point: np.ndarray | None = None,
        **kwargs,
    ):
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=kwargs.pop("timeout_seconds", 600),
        )

        self.n_semo_iter = n_semo_iter
        self.max_parallel_instances = max_parallel_instances
        self.ref_point = ref_point if ref_point is not None else _DEFAULT_REF_POINT.copy()

        get_data = GetData(
            data_dir=data_dir,
            max_instances=max_instances,
            file_filter=file_filter,
        )
        self._instances = get_data.generate_instances()

        eval_log = logging.getLogger("MPaGE.Evaluator")
        eval_log.info(
            f"BIMOVRPDTWEvaluation ready | "
            f"instances={len(self._instances)} | "
            f"semo_iter={n_semo_iter} | "
            f"ref_point={self.ref_point.tolist()}"
        )

    def evaluate_program(self, program_str: str, callable_func: Any):
        """Called by SecureEvaluator with the compiled program.

        We pass `program_str` to workers (not the callable) so each thread
        can re-exec independently without pickling a live function.
        """
        from llm4ad.base import TextFunctionProgramConverter
        try:
            function_name = TextFunctionProgramConverter.text_to_function(program_str).name
        except Exception:
            function_name = "select_neighbor"

        return evaluate(
            instances=self._instances,
            ref_point=self.ref_point,
            program_str=program_str,
            function_name=function_name,
            max_semo_iterations=self.n_semo_iter,
            max_parallel_instances=self.max_parallel_instances,
        )

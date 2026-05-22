from __future__ import annotations

import concurrent.futures
import time
import traceback
import logging
import os
from threading import Thread
import numpy as np

from .population import Population
from .profiler import EoHProfiler
from .prompt import EoHPrompt
from .sampler import EoHSampler
from ...base import (
    Evaluation, LLM, Function, Program, TextFunctionProgramConverter, SecureEvaluator
)
from ...tools.profiler import ProfilerBase
try:
    from llm4ad.utils.ui_events import emit_event
except ImportError:
    def emit_event(*args, **kwargs): pass
from ...tools.mpg_logger import setup_logging, get_logger


class MPaGE:
    def __init__(self,
                 llm: LLM,
                 llm_cluster: LLM,
                 evaluation: Evaluation,
                 profiler: ProfilerBase = None,
                 max_generations: int | None = 10,
                 max_sample_nums: int | None = 100,
                 pop_size: int = 0,
                 selection_num = 2,
                 use_e1_operator: bool = True,
                 use_e2_operator: bool = True,
                 use_m1_operator: bool = True,
                 use_m2_operator: bool = True,
                 num_samplers: int = 1,
                 num_evaluators: int = 1,
                 *,
                 resume_mode: bool = False,
                 initial_sample_num: int | None = None,
                 initial_sample_nums_max: int = 50,
                 debug_mode: bool = False,
                 llm_review = False,
                 multi_thread_or_process_eval: str = 'process',
                 **kwargs):
        """
        Args:
            llm             : an instance of 'llm4ad.base.LLM', which provides the way to query LLM.
            llm_cluster     : an instance of 'llm4ad.base.LLM', which provides the way to query LLM for clustering.
            evaluation      : an instance of 'llm4ad.base.Evaluator', which defines the way to calculate the score of a generated function.
            profiler        : an instance of 'llm4ad.method.eoh.EoHProfiler'. If you do not want to use it, you can pass a 'None'.
            max_generations : terminate after evolving 'max_generations' generations or reach 'max_sample_nums'.
            max_sample_nums : terminate after evaluating max_sample_nums functions (no matter the function is valid or not) or reach 'max_generations'.
            pop_size        : population size.
            selection_num   : number of selected individuals while crossover.
            use_e2_operator : if use e2 operator.
            use_m1_operator : if use m1 operator.
            use_m2_operator : if use m2 operator.
            llm_review      : Use LLM to review prior to crossover
            resume_mode     : in resume_mode, randsample will not evaluate the template_program, and will skip the init process. TODO: More detailed usage.
            debug_mode      : if set to True, we will print detailed information.
            multi_thread_or_process_eval: use 'concurrent.futures.ThreadPoolExecutor' or 'concurrent.futures.ProcessPoolExecutor' for the usage of
                multi-core CPU while evaluation. Please note that both settings can leverage multi-core CPU. As a result on my personal computer (Mac OS, Intel chip),
                setting this parameter to 'process' will faster than 'thread'. However, I do not sure if this happens on all platform so I set the default to 'thread'.
                Please note that there is one case that cannot utilize multi-core CPU: if you set 'safe_evaluate' argument in 'evaluator' to 'False',
                and you set this argument to 'thread'.
            **kwargs        : some args pass to 'llm4ad.base.SecureEvaluator'. Such as 'fork_proc'.
        """
        self._template_program_str = evaluation.template_program
        self._task_description_str = evaluation.task_description
        self._max_generations = max_generations
        self._max_sample_nums = max_sample_nums
        self._pop_size = pop_size
        self._selection_num = selection_num
        self._use_e2_operator = use_e2_operator
        self._use_m1_operator = use_m1_operator
        self._use_m2_operator = use_m2_operator
        self._num_samplers = num_samplers
        self._num_evaluators = num_evaluators
        self._resume_mode = resume_mode
        self._initial_sample_num = initial_sample_num
        self._initial_sample_nums_max = initial_sample_nums_max
        self._debug_mode = debug_mode
        self._multi_thread_or_process_eval = multi_thread_or_process_eval
        self.review = llm_review

        # function to be evolved
        self._function_to_evolve: Function = TextFunctionProgramConverter.text_to_function(self._template_program_str)
        self._function_to_evolve_name: str = self._function_to_evolve.name
        self._template_program: Program = TextFunctionProgramConverter.text_to_program(self._template_program_str)

        # population, sampler, and evaluator
        self._population = Population(pop_size=self._pop_size)
        llm.debug_mode = debug_mode
        self._sampler = EoHSampler(llm, self._template_program_str)
        self._cluster_sampler = EoHSampler(llm_cluster, self._template_program_str)
        self._evaluator = SecureEvaluator(evaluation, debug_mode=debug_mode, **kwargs)
        self._profiler = profiler
        if profiler is not None:
            self._profiler.record_parameters(llm, evaluation, self)  # ZL: Necessary

        # statistics
        self._tot_sample_nums = 0 if initial_sample_num is None else initial_sample_num

        # multi-thread executor for evaluation
        assert multi_thread_or_process_eval in ['thread', 'process']
        if multi_thread_or_process_eval == 'thread':
            self._evaluation_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=num_evaluators
            )
        else:
            self._evaluation_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=num_evaluators
            )

        # reset _initial_sample_nums_max 
        self._initial_sample_nums_max = max(self._initial_sample_nums_max, 2 * pop_size)

        # adjust population size
        if self._max_sample_nums >= 10000:
            if self._pop_size == 0:
                self._pop_size = 40
            elif abs(self._pop_size - 40) > 20:
                print(f"Warning: population size {self._pop_size} is not suitable, please reset it to 40.")
        elif self._max_sample_nums >= 1000:
            if self._pop_size == 0:
                self._pop_size = 20
            elif abs(self._pop_size - 20) > 10:
                print(f"Warning: population size {self._pop_size} is not suitable, please reset it to 20.")
        elif self._max_sample_nums >= 200:
            if self._pop_size == 0:
                self._pop_size = 10
            elif abs(self._pop_size - 10) > 5:
                print(f"Warning: population size {self._pop_size} is not suitable, please reset it to 10.")
        else:
            if self._pop_size == 0:
                self._pop_size = 5
            elif abs(self._pop_size - 5) > 5:
                print(f"Warning: population size {self._pop_size} is not suitable, please reset it to 5.")

        # ── Structured logging via mpg_logger ───────────────────────────────
        # Determine log directory from profiler (if available) or fall back
        _log_dir = "logs_motsp_tw"
        if profiler is not None and hasattr(profiler, '_log_dir') and profiler._log_dir:
            _log_dir = profiler._log_dir
        setup_logging(_log_dir)

        self.logger     = get_logger("MPaGE.Evolution")   # evolution / operator events
        self._llm_log   = get_logger("MPaGE.LLM")         # LLM prompt / response events
        self._eval_log  = get_logger("MPaGE.Evaluator")   # evaluation events

        self.logger.info(
            f"[INIT] MPaGE Initialized | "
            f"max_generations={max_generations} | "
            f"max_sample_nums={max_sample_nums} | "
            f"pop_size={self._pop_size} | "
            f"num_samplers={num_samplers} | "
            f"num_evaluators={num_evaluators}"
        )

    def _sample_evaluate_register(self, prompt, operator_name="Unknown"):
        """Sample a function using the given prompt -> evaluate it by submitting
        to the process/thread pool -> add the function to the population and
        register it to the profiler.
        """
        cur_gen         = self._population.generation
        in_gen_progress = len(self._population._next_gen_pop) + 1

        self.logger.info(
            f"[{operator_name}] [GEN={cur_gen}] "
            f"[SAMPLE {self._tot_sample_nums + 1}/{self._max_sample_nums}] "
            f"In-gen progress: {in_gen_progress}/{self._pop_size}"
        )

        max_retries = 3
        for attempt in range(max_retries):
            # ── Sample from LLM ─────────────────────────────────────────────────
            sample_start = time.time()
            self._llm_log.debug(
                f"[{operator_name}] [GEN={cur_gen}] Sending prompt to LLM "
                f"(len={len(prompt)} chars, attempt={attempt+1}/{max_retries})"
            )
            
            emit_event("llm_prompt", {
                "prompt": prompt,
                "status": f"Sample {self._tot_sample_nums + 1}/{self._max_sample_nums} (Gen {cur_gen}) - Attempt {attempt+1}"
            })
            
            thought, func = self._sampler.get_thought_and_function(
                prompt, self._llm_log
            )
            sample_time = time.time() - sample_start

            self._llm_log.info(
                f"[{operator_name}] [GEN={cur_gen}] LLM responded in "
                f"{sample_time:.2f}s | thought={'<ok>' if thought else '<none>'} | "
                f"func={'<ok>' if func else '<none>'}"
            )
            
            # Send the LLM's raw response to the UI
            try:
                raw_response = self._sampler._llm.last_response if hasattr(self._sampler, '_llm') and hasattr(self._sampler._llm, 'last_response') else f"Thought:\n{thought}\n\nCode:\n{str(func)}"
            except Exception:
                raw_response = f"Thought:\n{thought}\n\nCode:\n{str(func)}"
                
            emit_event("llm_response", {
                "time": round(sample_time, 2),
                "response": raw_response
            })

            if thought is None or func is None:
                self.logger.error(
                    f"[{operator_name}] [GEN={cur_gen}] Sampling FAILED "
                    f"(thought={'None' if thought is None else 'ok'}, "
                    f"func={'None' if func is None else 'ok'})"
                )
                if attempt < max_retries - 1:
                    continue
                return

            # ── Convert to Program ───────────────────────────────────────────────
            program = TextFunctionProgramConverter.function_to_program(
                func, self._template_program
            )
            if program is None:
                self.logger.error(
                    f"[{operator_name}] [GEN={cur_gen}] "
                    "Failed to convert function to Program."
                )
                if attempt < max_retries - 1:
                    continue
                return

            # ── Evaluate ─────────────────────────────────────────────────────────
            self._eval_log.info(
                f"[{operator_name}] [GEN={cur_gen}] Submitting program for evaluation..."
            )
            score, eval_time = self._evaluation_executor.submit(
                self._evaluator.evaluate_program_record_time,
                program
            ).result()

            # ── Record results ───────────────────────────────────────────────────
            func.score        = score
            func.evaluate_time = eval_time
            func.algorithm    = thought
            func.sample_time  = sample_time

            self._eval_log.info(
                f"[{operator_name}] [GEN={cur_gen}] "
                f"Eval complete | score={score} | eval_time={eval_time:.2f}s"
            )

            # Check if successful
            if score is not None and score != 0.0 and score != (0.0,):
                break
                
            # Extract last known error from log for specific feedback
            import io, logging as _logging
            _err_msg = getattr(self, '_last_eval_error', 'runtime error or scored 0.0')
                
            self.logger.warning(
                f"[{operator_name}] [GEN={cur_gen}] Heuristic crashed or scored 0.0 on attempt {attempt+1}. "
                f"Retrying..." if attempt < max_retries - 1 else f"Giving up."
            )
            emit_event("llm_error", {
                "error": f"Attempt {attempt+1}/{max_retries} failed. Retrying..." if attempt < max_retries - 1 else "Giving up."
            })
            
            # Append reflection feedback to prompt for the next attempt
            if attempt < max_retries - 1:
                prompt += (
                    "\n\n[SYSTEM FEEDBACK]\n"
                    "Your previous code failed at runtime. Common causes:\n"
                    "- Division by zero or NaN probabilities: when archive has 1 element, "
                    "normalization (max-min=0) produces NaN. Always add guards like `if e1_max == e1_min: ...`.\n"
                    "- `crowding.sum()` can be `inf` when boundary elements are set to `np.inf`, "
                    "making `probs = crowding / crowding.sum()` = NaN. Use `np.nan_to_num(probs)` or clamp.\n"
                    "- Check array bounds (never index past array length).\n"
                    "Please generate a robust fixed version that handles edge cases."
                )

        if self._profiler is not None:
            self._profiler.register_function(func)
            if isinstance(self._profiler, EoHProfiler):
                self._profiler.register_population(self._population)
            self._tot_sample_nums += 1

        # ── Register to population ───────────────────────────────────────────
        self._population.register_function(func)

        # Periodic global-progress banner
        if self._max_sample_nums and self._tot_sample_nums % 10 == 0:
            self.logger.info(
                f"═══ PROGRESS: {self._tot_sample_nums}/{self._max_sample_nums} "
                f"samples | gen={cur_gen} ═══"
            )

    def _thread_do_evolutionary_operator(self):
        def continue_loop():
            if self._max_generations is None and self._max_sample_nums is None:
                return True
            continue_until_reach_gen    = False
            continue_until_reach_sample = False
            if self._max_generations is not None:
                if self._population.generation < self._max_generations:
                    continue_until_reach_gen = True
            if self._max_sample_nums is not None:
                if self._tot_sample_nums < self._max_sample_nums:
                    continue_until_reach_sample = True
            return continue_until_reach_gen and continue_until_reach_sample

        while continue_loop():
            cur_gen = self._population.generation
            try:
                self.logger.info(
                    f"[EVOLVE] [GEN={cur_gen}] Starting evolutionary step"
                )
                indivs = self._population.selection(self._selection_num)
                self.logger.info(
                    f"[EVOLVE] [GEN={cur_gen}] Selected {len(indivs)} parents"
                )

                # ── Semantic clustering ──────────────────────────────────────
                if len(indivs) >= 3:
                    self.logger.info(
                        f"[CLUSTER] [GEN={cur_gen}] Running semantic clustering "
                        f"on {len(indivs)} parents"
                    )
                    prompt_cluster = EoHPrompt.get_prompt_cluster(
                        self._task_description_str, indivs, self._function_to_evolve
                    )
                    group = self._cluster_sampler.get_thought(
                        prompt_cluster, self._llm_log
                    )
                    self.logger.info(
                        f"[CLUSTER] [GEN={cur_gen}] Grouping result: {group}"
                    )
                    indivs = self._population.selection_cluster(group, indivs)
                    self.logger.info(
                        f"[CLUSTER] [GEN={cur_gen}] Refined to {len(indivs)} parents"
                    )

                # ── E1 operator (crossover) ──────────────────────────────────
                if self.review:
                    self.logger.info(f"[E1_OP] [GEN={cur_gen}] Requesting LLM review")
                    prompt_sug = EoHPrompt.get_prompt_suggestions_only(
                        self._task_description_str, indivs, self._function_to_evolve
                    )
                    prompt = EoHPrompt.get_prompt_e1(
                        self._task_description_str, indivs,
                        self._function_to_evolve, prompt_sug
                    )
                else:
                    prompt = EoHPrompt.get_prompt_e1(
                        self._task_description_str, indivs, self._function_to_evolve
                    )

                self._sample_evaluate_register(prompt, "E1_OPERATOR")
                if not continue_loop():
                    break

                # ── E2 operator (backbone crossover) ─────────────────────────
                if self._use_e2_operator:
                    self.logger.info(f"[E2_OP] [GEN={cur_gen}] Starting E2 operator")
                    indivs = self._population.selection(self._selection_num)
                    if len(indivs) >= 3:
                        self.logger.info(
                            f"[CLUSTER] [GEN={cur_gen}] Clustering for E2"
                        )
                        prompt_cluster = EoHPrompt.get_prompt_cluster(
                            self._task_description_str, indivs, self._function_to_evolve
                        )
                        group = self._cluster_sampler.get_thought(
                            prompt_cluster, self._llm_log
                        )
                        self.logger.info(
                            f"[CLUSTER] [GEN={cur_gen}] E2 grouping: {group}"
                        )
                        indivs = self._population.selection_cluster(group, indivs)

                    if self.review:
                        self.logger.info(
                            f"[E2_OP] [GEN={cur_gen}] Requesting LLM review for E2"
                        )
                        prompt_sug = EoHPrompt.get_prompt_suggestions_only(
                            self._task_description_str, indivs, self._function_to_evolve
                        )
                        prompt = EoHPrompt.get_prompt_e2(
                            self._task_description_str, indivs,
                            self._function_to_evolve, prompt_sug
                        )
                    else:
                        prompt = EoHPrompt.get_prompt_e2(
                            self._task_description_str, indivs, self._function_to_evolve
                        )

                    self._sample_evaluate_register(prompt, "E2_OPERATOR")
                    if not continue_loop():
                        break

                # ── M1 operator (code-style mutation) ───────────────────────
                if self._use_m1_operator:
                    self.logger.info(f"[M1_OP] [GEN={cur_gen}] Starting M1 operator")
                    indiv  = self._population.selection(1)[0]
                    prompt = EoHPrompt.get_prompt_m1(
                        self._task_description_str, indiv, self._function_to_evolve
                    )
                    self._sample_evaluate_register(prompt, "M1_OPERATOR")
                    if not continue_loop():
                        break

                # ── M2 operator (parameter mutation) ────────────────────────
                if self._use_m2_operator:
                    self.logger.info(f"[M2_OP] [GEN={cur_gen}] Starting M2 operator")
                    indiv  = self._population.selection(1)[0]
                    prompt = EoHPrompt.get_prompt_m2(
                        self._task_description_str, indiv, self._function_to_evolve
                    )
                    self._sample_evaluate_register(prompt, "M2_OPERATOR")
                    if not continue_loop():
                        break

            except KeyboardInterrupt:
                self.logger.warning(
                    f"[EVOLVE] [GEN={cur_gen}] KeyboardInterrupt — stopping evolution."
                )
                break
            except Exception as e:
                self.logger.error(
                    f"[EVOLVE] [GEN={cur_gen}] Unexpected error: {e}",
                    exc_info=self._debug_mode,
                )
                if self._debug_mode:
                    traceback.print_exc()
                    exit()
                continue
            
            # ── Emit per-generation best HV to UI Chart ─────────────────────
            self._emit_population_hv(cur_gen + 1)

        # shutdown evaluation_executor
        try:
            self._evaluation_executor.shutdown(cancel_futures=True)
        except:
            pass

    def _thread_init_population(self):
        """Repeat {sample → evaluate → register} to initialise the population."""
        cnt = 0
        while self._population.generation == 0:
            try:
                prompt = EoHPrompt.get_prompt_i1(
                    self._task_description_str, self._function_to_evolve
                )
                self.logger.info(
                    f"[INIT] Sampling heuristic {cnt + 1} | "
                    f"min_pop_needed={self._pop_size} | "
                    f"total_so_far={self._tot_sample_nums}"
                )
                self._sample_evaluate_register(prompt, "INIT")
                cnt += 1
                if self._tot_sample_nums > self._initial_sample_nums_max:
                    self.logger.warning(
                        f"[INIT] Population NOT filled after "
                        f"{self._initial_sample_nums_max} samples — proceeding anyway."
                    )
                    break
            except Exception as e:
                self.logger.error(
                    f"[INIT] Error during init sampling: {e}",
                    exc_info=self._debug_mode,
                )
                if self._debug_mode:
                    traceback.print_exc()
                    exit()
                continue
        
        # After initial population is filled, emit best HV as Gen 0
        self._emit_population_hv(0)

    def _emit_population_hv(self, gen_label: int | str):
        """Find the best individual in the current population and emit its HV to UI."""
        try:
            from llm4ad.utils.ui_events import emit_event as _emit_ev
            
            # Extract scores from population
            pop_scores = []
            for ind in self._population._population:
                if ind.score is None: continue
                # Handle both scalar and tuple scores
                if isinstance(ind.score, (tuple, list)):
                    s = ind.score[0]
                else:
                    s = ind.score
                if s not in (0.0, 1.0, -1.0):
                    pop_scores.append(s)
            
            if not pop_scores:
                return

            # Best neg_hv is the minimum score
            best_neg_hv = min(pop_scores)
            best_hv = -float(best_neg_hv)

            # Normalization
            # Try to get ref_point from evaluator to calculate max volume
            norm_factor = 25000.0 # Default for [500, 50]
            try:
                if hasattr(self._evaluator, '_evaluation') and hasattr(self._evaluator._evaluation, 'ref_point'):
                    rp = self._evaluator._evaluation.ref_point
                    norm_factor = float(np.prod(rp))
            except:
                pass
            
            norm_hv = min(1.0, max(0.0, best_hv / norm_factor))
            
            _emit_ev("hv_update", {
                "gen": gen_label,
                "hv": round(norm_hv, 4)
            })
            
            self.logger.info(f"[EVOLVE] Population HV updated | Gen={gen_label} | HV={best_hv:.2f} | NormHV={norm_hv:.4f}")
            
        except Exception as e:
            self.logger.debug(f"[EVOLVE] Failed to emit population HV: {e}")

    def _init_population(self):
        sampler_threads = [
            Thread(target=self._thread_init_population, name=f"Sampler-{i}")
            for i in range(self._num_samplers)
        ]
        self.logger.info(
            f"[INIT] Launching {self._num_samplers} sampler thread(s) "
            f"to fill initial population (target size={self._pop_size})"
        )
        for t in sampler_threads:
            t.start()
        for t in sampler_threads:
            t.join()
        self.logger.info(
            f"[INIT] Population initialised | size={len(self._population)} | "
            f"total_samples={self._tot_sample_nums}"
        )

    def _do_sample(self):
        sampler_threads = [
            Thread(target=self._thread_do_evolutionary_operator, name=f"EvoSampler-{i}")
            for i in range(self._num_samplers)
        ]
        self.logger.info(
            f"[EVOLVE] Launching {self._num_samplers} evolutionary sampler thread(s)"
        )
        for t in sampler_threads:
            t.start()
        for t in sampler_threads:
            t.join()
        self.logger.info("[EVOLVE] All evolution threads finished.")

    def run(self):
        self.logger.info(
            "═" * 60 + "\n"
            "  MPaGE RUN STARTED\n" +
            "═" * 60
        )
        if not self._resume_mode:
            self._init_population()

        self._do_sample()

        self.logger.info(
            "═" * 60 + "\n"
            "  MPaGE RUN COMPLETE\n" +
            "═" * 60
        )
        if self._profiler is not None:
            self._profiler.finish()



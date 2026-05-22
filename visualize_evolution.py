import json
import os
import time
import concurrent.futures
from typing import List, Tuple, Any
import math
import random

import numpy as np
import matplotlib.pyplot as plt
from pymoo.indicators.hv import HV

from llm4ad.task.optimization.movrp_dtw.get_instance import GetData
from llm4ad.task.optimization.movrp_dtw.simulator import (
    random_vrp_solution, simulate_routes, check_constraint,
    dominates, equal_objectives
)

LOG_DIR = "/home/maimanh/Evolution/MPaGE/logs_movrp_dtw/20260514_214940_Problem_MPaGE"
POP_DIR = os.path.join(LOG_DIR, "population")
PLOT_DIR = os.path.join(LOG_DIR, "plots")
HTML_FILE = os.path.join(LOG_DIR, "evolution_viz.html")

os.makedirs(PLOT_DIR, exist_ok=True)

# Parameter for evaluation
N_SEMO_ITER = 200
INIT_ARCHIVE_SIZE = 50
REF_POINT = np.array([1.1, 1.1])

def evaluate_heuristic(args):
    pop_idx, heur_idx, function_code, problem_instance = args
    
    # 1. Setup execution environment
    ns = {
        "math": math,
        "random": random,
        "np": np,
        "List": List,
        "Tuple": Tuple,
        "Any": Any,
    }
    
    try:
        exec(function_code, ns)
        # Find the function (assuming it's called select_neighbor or similar)
        func_name = None
        for name in ns:
            if callable(ns[name]) and name != "List" and name != "Tuple" and name != "Any":
                func_name = name
                break
        
        if not func_name:
            raise ValueError("Could not find function in code")
            
        select_neighbor = ns[func_name]
    except Exception as e:
        return pop_idx, heur_idx, None, 0.0, f"Compile Error: {e}"

    problem_dict = problem_instance.to_dict()
    
    # 2. Init archive
    archive = []
    for _ in range(INIT_ARCHIVE_SIZE):
        routes = random_vrp_solution(problem_instance)
        obj = simulate_routes(routes, problem_instance)
        dominated = any(dominates(f_a, obj) or equal_objectives(f_a, obj) for _, f_a in archive)
        if not dominated:
            archive = [(a, f_a) for a, f_a in archive if not dominates(obj, f_a)]
            archive.append((routes, obj))

    # 3. SEMO Loop
    error_msg = None
    error_count = 0
    for _ in range(N_SEMO_ITER):
        try:
            new_routes = select_neighbor(archive, problem_dict)
            if not check_constraint(new_routes, problem_instance):
                continue
            obj = simulate_routes(new_routes, problem_instance)
            
            dominated_or_dup = any(dominates(f_a, obj) or equal_objectives(f_a, obj) for _, f_a in archive)
            if not dominated_or_dup:
                archive = [(a, f_a) for a, f_a in archive if not dominates(obj, f_a)]
                archive.append((new_routes, obj))
        except Exception as e:
            error_count += 1
            if error_msg is None:
                error_msg = str(e)
            
    if error_count == N_SEMO_ITER:
        return pop_idx, heur_idx, None, 0.0, f"Runtime Error: {error_msg}"
        
    # 4. Calculate HV and plot points
    objs = np.array([obj for _, obj in archive])
    hv_val = float(HV(ref_point=REF_POINT)(objs))
    
    return pop_idx, heur_idx, objs, hv_val, None

def main():
    print("Loading problem instance...")
    gd = GetData('/home/maimanh/Evolution/vrpr/datasets/100', max_instances=1)
    instances = gd.generate_instances()
    problem_instance = instances[0]
    
    tasks = []
    
    print("Reading population files...")
    for pop_idx in range(1, 10):
        pop_file = os.path.join(POP_DIR, f"pop_{pop_idx}.json")
        if not os.path.exists(pop_file):
            print(f"Warning: {pop_file} not found.")
            continue
            
        with open(pop_file, 'r') as f:
            pop_data = json.load(f)
            
        for heur_idx, heur in enumerate(pop_data):
            tasks.append((pop_idx, heur_idx, heur['function'], problem_instance))
            
    print(f"Submitting {len(tasks)} tasks for parallel evaluation...")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        for res in executor.map(evaluate_heuristic, tasks):
            results.append(res)
            print(f"Finished Pop {res[0]} Heur {res[1]}")
            
    print("Generating plots and HTML...")
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Evolution Visualization</title>
        <style>
            body { font-family: sans-serif; margin: 20px; background-color: #f5f5f5;}
            h1 { text-align: center; }
            .grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 15px; }
            .pop-section { margin-bottom: 40px; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .pop-title { border-bottom: 2px solid #333; padding-bottom: 10px; margin-bottom: 20px; }
            .card { border: 1px solid #ddd; padding: 10px; text-align: center; border-radius: 5px; background: #fff;}
            .card img { max-width: 100%; height: auto; border: 1px solid #eee; }
            .hv { font-weight: bold; color: #d32f2f; margin-top: 10px; }
            .error { color: red; font-size: 0.9em; word-wrap: break-word; }
        </style>
    </head>
    <body>
        <h1>MO-VRP-DTW Pareto Front Evolution</h1>
    """
    
    # Group results by population
    pops = {}
    for res in results:
        pop_idx, heur_idx, objs, hv_val, err = res
        if pop_idx not in pops:
            pops[pop_idx] = []
        pops[pop_idx].append((heur_idx, objs, hv_val, err))
        
    for pop_idx in sorted(pops.keys()):
        html_content += f'<div class="pop-section"><h2 class="pop-title">Population {pop_idx}</h2><div class="grid">'
        
        heuristics = sorted(pops[pop_idx], key=lambda x: x[0])
        for heur_idx, objs, hv_val, err in heuristics:
            img_filename = f"plot_p{pop_idx}_h{heur_idx}.png"
            img_path = os.path.join(PLOT_DIR, img_filename)
            
            if err is None and objs is not None:
                # Plot
                plt.figure(figsize=(5, 4))
                plt.scatter(objs[:, 0], objs[:, 1], c='blue', alpha=0.6, edgecolors='w', s=50)
                plt.scatter([1.1], [1.1], c='red', marker='x', s=100, label='Ref Point')
                plt.xlim(0, 1.15)
                plt.ylim(0, 1.15)
                plt.xlabel("Distance (e1)")
                plt.ylabel("Fail Rate (e2)")
                plt.title(f"Pop {pop_idx} - Heuristic {heur_idx}")
                plt.grid(True, linestyle='--', alpha=0.5)
                plt.tight_layout()
                plt.savefig(img_path)
                plt.close()
                
                html_content += f'''
                <div class="card">
                    <h3>Heuristic {heur_idx}</h3>
                    <img src="plots/{img_filename}" alt="Plot">
                    <div class="hv">HV: {hv_val:.6f}</div>
                </div>
                '''
            else:
                html_content += f'''
                <div class="card">
                    <h3>Heuristic {heur_idx}</h3>
                    <div style="height: 200px; display: flex; align-items: center; justify-content: center; background: #ffebee;">
                        <span class="error">{err}</span>
                    </div>
                    <div class="hv">HV: 0.000000</div>
                </div>
                '''
                
        html_content += '</div></div>'
        
    html_content += "</body></html>"
    
    with open(HTML_FILE, 'w') as f:
        f.write(html_content)
        
    print(f"Done! HTML saved to {HTML_FILE}")

if __name__ == "__main__":
    main()

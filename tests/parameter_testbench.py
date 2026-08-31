import time
import torch
from sympy import poly, symbols
import csv

from src.simulated_bifurcation import maximize, minimize
import subprocess
import re

def get_ram_usage_mb():
    try:
        process = subprocess.Popen(['tegrastats'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        output = process.stdout.readline().decode('utf-8')
        process.kill()
        print("[tegrastats] Raw output:", output)
        match = re.search(r"RAM (\d+)/(\d+)MB", output)
        if match:
            used = int(match.group(1))
            total = int(match.group(2))
            return used
        else:
            print("[tegrastats] RAM match not found.")
            return None
    except Exception as e:
        print("[tegrastats] Error running tegrastats:", e)
        return None

def measure_performance(func, *args, **kwargs):
    ram_before = get_ram_usage_mb()
    start_time = time.perf_counter()

    result = func(*args, **kwargs)

    end_time = time.perf_counter()
    ram_after = get_ram_usage_mb()

    execution_time = end_time - start_time
    if ram_before is not None and ram_after is not None:
        ram_used = ram_after - ram_before
        print(f"Memory Usage Delta: {ram_used:+} MB ({ram_before} → {ram_after})")
    else:
        ram_used = None
        print("Memory Usage: N/A")

    print(f"Execution Time: {execution_time:.6f} seconds")

    return result, execution_time, ram_used

matrix = torch.tensor([
    [0, 1, -1],
    [1, 0, 2],
    [-1, 2, 0],
], dtype=torch.float32)

vector = torch.tensor([1, 2, -3], dtype=torch.float32)
constant = 1

x, y, z = symbols("x y z")
expression = poly(
    x * y - x * z + y * x + 2 * y * z - z * x + 2 * z * y + x + 2 * y - 3 * z + 1
)

# Parameters to evaluate
# precisions = ["int3", "int5", "int10"]
precisions = ["int10"]
# agents_list = [1, 10, 50]
agents_list = [10]
params_list = [
#    {"sampling_period": 30, "convergence_threshold": 50, "use_window": True},
    {"sampling_period": 10, "convergence_threshold": 10, "use_window": False}
]

# max_steps_list = [1000, 5000, 10000]
max_steps_list = [5000]

results = []

# Run benchmark across combinations
for precision in precisions:
    for agents in agents_list:
        for max_steps in max_steps_list:
            for params in params_list:
                print(f"\n--- Precision: {precision}, Agents: {agents}, MaxSteps: {max_steps}, Params: {params} ---")
                process = subprocess.Popen(['tegrastats', '--interval', '100', '--logfile', 'util.txt'])
                result, exec_time, ram_delta = measure_performance(
                    minimize,  # or maximize
                    matrix,
                    vector,
                    constant,
                    domain=precision,
                    agents=agents,
                    max_steps=max_steps,
                    dtype=torch.float32,
                    device='cpu',
                    **params
                )
                process.kill()
                best_comb, best_val = result
                print(best_comb)
                results.append([
                    precision, agents, max_steps,
                    params["sampling_period"],
                    params["convergence_threshold"],
                    params["use_window"],
                    exec_time, ram_delta, best_val.item()
                ])

# Save benchmark results to CSV
with open("benchmark_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Precision", "Agents", "MaxSteps",
        "SamplingPeriod", "ConvergenceThreshold", "UseWindow",
        "ExecutionTime(s)", "MemoryDelta(MB)", "BestValue"
    ])
    writer.writerows(results)

print("Benchmarking complete. Results saved to benchmark_results.csv")


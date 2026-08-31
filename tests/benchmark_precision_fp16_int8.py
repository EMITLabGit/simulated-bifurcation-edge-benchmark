import time
import torch
import csv
from src.simulated_bifurcation import minimize

def measure_performance(func, *args, **kwargs):
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    execution_time = end_time - start_time
    return result, execution_time

# Problem Setup: 3-variable quadratic problem
matrix = torch.tensor([
    [0, 1, -1],
    [1, 0, 2],
    [-1, 2, 0],
], dtype=torch.float32)

vector = torch.tensor([1, 2, -3], dtype=torch.float32)
constant = 1

# Parameters to evaluate
precisions = ["int8", "fp16"]
agents = 10
max_steps = 5000
sampling_period = 30
convergence_threshold = 50
use_window = True

results = []

# Run benchmark across precision types
for precision in precisions:
    if precision == "int8":
        domain = "int8"
        dtype = torch.int8
        matrix_precision = matrix.to(dtype)
        vector_precision = vector.to(dtype)
    elif precision == "fp16":
        domain = "int16"
        dtype = torch.float16
        matrix_precision = matrix.to(dtype)
        vector_precision = vector.to(dtype)

    print(f"\n--- Precision: {precision.upper()} ---")
    result, exec_time = measure_performance(
        minimize,
        matrix_precision,
        vector_precision,
        constant,
        domain=domain,
        agents=agents,
        max_steps=max_steps,
        dtype=dtype,
        sampling_period=sampling_period,
        convergence_threshold=convergence_threshold,
        use_window=use_window
    )
    best_comb, best_val = result
    results.append([
        precision.upper(),
        exec_time,
        best_val.item()
    ])

# Save benchmark results to CSV
with open("benchmark_results_fp16_int8.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Precision", "ExecutionTime(s)", "BestValue"])
    writer.writerows(results)

print("Benchmarking complete. Results saved to benchmark_results_fp16_int8.csv")

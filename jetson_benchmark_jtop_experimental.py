# Function separated from maxcut since this only runs on the jetson

import maxcut
import numpy as np
import src.simulated_bifurcation as sb
import os
import sys
import torch
import csv
from jtop import jtop
import threading
import time
import json
from tests.benchmarker import get_ram_usage_mb, measure_performance


def stats_sampler(stop_event, sample_interval, sample_buffer):
    with jtop() as jetson:
        print("[Stats] Sampling started...")

        while not stop_event.is_set() and jetson.ok():
            print("[Stats] Sampled")
            stats = jetson.stats
            sample = {
                "gpu": stats["GPU"],
                "cpu1": stats["CPU1"], 
                "cpu2": stats["CPU2"],
                "cpu3": stats["CPU3"],
                "cpu4": stats["CPU4"],
                "cpu5": stats["CPU5"],
                "cpu6": stats["CPU6"],
                "ram": stats["RAM"]
            }
            sample_buffer.append(sample)
    print("[Stats] Sampling stopped.")


def run_minimize(array, device, max_steps):
    spin_vector, spin_value = sb.minimize(array, domain='spin', device=device, max_steps=max_steps, dtype=torch.float32, agents=128)

def threaded_testbench_maxcut(input_file, device='cpu', max_steps=10000):

    # Import the data
    num_nodes, num_edges, array = maxcut.import_maxcut(input_file)

    # Store samples
    sample_buffer = []

#    stop_event = threading.Event()
#
#    # Start sampler thread
#    sampler_thread = threading.Thread(
#        target=stats_sampler,
#        args=(stop_event, 0.05, sample_buffer),
#        daemon=True,
#    )
#    sampler_thread.start()

    # Start workload

#    run_thread = threading.Thread(target=run_minimize, args=(array, device, max_steps), daemon=True)

    start = time.perf_counter()
    spin_vector, spin_value = sb.minimize(array, domain='spin', device=device, max_steps=max_steps, dtype=torch.float32, agents=128)
#    run_thread.start()
    end = time.perf_counter()

    # Signal sampler to stop
#    run_thread.join()
#    stop_event.set()
#    sampler_thread.join()
    elapsed = end - start

    cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))

    run_data = {
        "input_file": input_file,
        "device": device,
        "maxsteps": max_steps,
        "runtime": elapsed,
        "cutsize": cut_value,
        "sample_buffer": sample_buffer
    }

    print("[Main] Benchmark complete!")
    return run_data


def threaded_testbench_maxcut_directory(dir_path, device='cpu', max_steps=10000):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []

    total_tests = len(input_files)
    test_number = 1
    
    for in_file in input_files:

        fully_qualified = os.path.join(dir_path, in_file)
        print(f"Test {test_number}/{total_tests}: Currently {device} testing {in_file}")

        current_test = threaded_testbench_maxcut(fully_qualified, device=device, max_steps=max_steps)
        results.append(current_test)

    return results


def threaded_export_results(run_data, json_path, indent: int = 2):
    # Normalize to list
    if isinstance(run_data, dict):
        data_to_write = [run_data]
    elif isinstance(run_data, list):
        data_to_write = run_data
    else:
        raise ValueError("run_data must be a dict or list of dicts")

    # Write JSON
    with open(json_path, "w") as f:
        json.dump(data_to_write, f, indent=indent)

    print(f"Saved {len(data_to_write)} record(s) to {json_path}")


def threaded_import_results(json_path):
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"No such file: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Normalize single-dict to list-of-dicts
    if isinstance(data, dict):
        return [data]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(
            f"JSON root is neither a dict nor a list — got {type(data)}"
        )


# For testing a single dataset
test_file = "MAXCUT_datasets/60-node_binary/10_density/g60_10_6000.txt"
result1 = threaded_testbench_maxcut(test_file, device='cpu')
#result2 = threaded_testbench_maxcut(test_file, device='cuda')

threaded_export_results(result1, "single_cpu.json")
#threaded_export_results(result2, "single_cuda.json")



# results_cpu = threaded_testbench_maxcut_directory(maxcut.MAXCUT_ARBITRARY_DIR, device='cpu', max_steps=100000)
# results_cuda = threaded_testbench_maxcut_directory(maxcut.MAXCUT_ARBITRARY_DIR, device='cuda', max_steps=1000000)

# threaded_export_results(results_cuda, "cuda_results_arbitrary.json")
# threaded_export_results(results_cpu, "cpu_results_arbitrary.json")


# results_cpu = threaded_testbench_maxcut_directory(os.path.join(maxcut.MAXCUT_DATASET_DIR, "Heavy"), device='cpu', max_steps=100000)
# results_cuda = threaded_testbench_maxcut_directory(os.path.join(maxcut.MAXCUT_DATASET_DIR, "Heavy"), device='cuda', max_steps=1000000)


# threaded_export_results(results_cuda, "cuda_results_heavy.json")
# threaded_export_results(results_cpu, "cpu_results_heavy.json")



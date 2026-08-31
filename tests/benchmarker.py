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

    # Commenting out since this execution time includes a lot of software setup overhead (building model and such)
    # print(f"Execution Time: {execution_time:.6f} seconds")

    # Result now includes is a tuple of (spin_vector, spin_value, execution_time)
    
    return result, execution_time, ram_used


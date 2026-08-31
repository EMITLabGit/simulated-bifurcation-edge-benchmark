import time
import torch
import psutil
import os
from sympy import poly, symbols
import subprocess
import re
import threading
import time

from src.simulated_bifurcation import maximize, minimize

matrix = torch.tensor(
    [
        [0, 1, -1],
        [1, 0, 2],
        [-1, 2, 0],
    ],
    dtype=torch.float32,
)
vector = torch.tensor([1, 2, -3], dtype=torch.float32)
constant = 1

x, y, z = symbols("x y z")
expression = poly(
    x * y - x * z + y * x + 2 * y * z - z * x + 2 * z * y + x + 2 * y - 3 * z + 1
)

tegrastats_output = []

def get_ram_usage_mb():
    try:
        # Run tegrastats once and capture a single line
        process = subprocess.Popen(['tegrastats'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        output = process.stdout.readline().decode('utf-8')
        process.kill()  # Stop tegrastats immediately

        print("[tegrastats] Raw output:", output)

        # Parse RAM usage using regex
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
        print("Memory Usage: N/A")

    print(f"Execution Time: {execution_time:.6f} seconds")

    return result

def test_minimize_spin():
    print("\nRunning test_minimize_spin (Matrix)...")
    # Run in FP32 precision
    best_combination, best_value = measure_performance(
        minimize, matrix, vector, constant, domain="spin", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([1, -1, 1], dtype=torch.float16), best_combination)
    assert -11 == best_value

    print("\nRunning test_minimize_spin (Expression)...")
    # Run in FP32 precision
    best_combination, best_value = measure_performance(
        minimize, expression, domain="spin", dtype=torch.float32
    )

    assert torch.equal(torch.tensor([1, -1, 1], dtype=torch.float32), best_combination)
    assert -11 == best_value


def test_minimize_binary():
    print("\nRunning test_minimize_binary (Matrix)...")
    best_combination, best_value = measure_performance(
        minimize, matrix, vector, constant, domain="binary", dtype=torch.float32
    )

    assert torch.equal(torch.tensor([1, 0, 1], dtype=torch.float32), best_combination)
    assert -3 == best_value

    print("\nRunning test_minimize_binary (Expression)...")
    best_combination, best_value = measure_performance(
        minimize, expression, domain="binary", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([1, 0, 1], dtype=torch.float32), best_combination)
    assert -3 == best_value


def test_minimize_integer():
    print("\nRunning test_minimize_integer (Matrix)...")
    # Measure performance for the first minimize call
    best_combination, best_value = measure_performance(
        minimize, matrix, vector, constant, domain="int3", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([7, 0, 7], dtype=torch.float32), best_combination)
    assert -111 == best_value

    print("\nRunning test_minimize_integer (Expression)...")
    # Measure performance for the second minimize call
    best_combination, best_value = measure_performance(
        minimize, expression, domain="int3", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([7, 0, 7], dtype=torch.float32), best_combination)
    assert -111 == best_value

def test_maximize_spin():
    print("\nRunning test_maximize_spin (Matrix)...")
    best_combination, best_value = measure_performance(
        maximize, matrix, vector, constant, domain="spin", dtype=torch.float32
    )
    assert (
        torch.equal(best_combination, torch.tensor([1, -1, -1], dtype=torch.float32))
        or torch.equal(best_combination, torch.tensor([1, 1, -1], dtype=torch.float32))
    )
    assert 7 == best_value

    print("\nRunning test_maximize_spin (Expression)...")
    best_combination, best_value = measure_performance(
        maximize, expression, domain="spin", dtype=torch.float32
    )
    assert (
        torch.equal(best_combination, torch.tensor([1, -1, -1], dtype=torch.float32))
        or torch.equal(best_combination, torch.tensor([1, 1, -1], dtype=torch.float32))
    )
    assert 7 == best_value

def test_maximize_binary():
    print("\nRunning test_maximize_binary (Matrix)...")
    best_combination, best_value = measure_performance(
        maximize, matrix, vector, constant, domain="binary", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([1, 1, 0], dtype=torch.float32), best_combination)
    assert 6 == best_value

    print("\nRunning test_maximize_binary (Expression)...")
    best_combination, best_value = measure_performance(
        maximize, expression, domain="binary", dtype=torch.float32
    )

    assert torch.equal(torch.tensor([1, 1, 0], dtype=torch.float32), best_combination)
    assert 6 == best_value


def test_maximize_integer():
    print("\nRunning test_maximize_integer (Matrix)...")
    best_combination, best_value = measure_performance(
        maximize, matrix, vector, constant, domain="int2", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([3, 3, 3], dtype=torch.float32), best_combination)
    assert 37 == best_value

    print("\nRunning test_maximize_integer (Expression)...")
    best_combination, best_value = measure_performance(
        maximize, expression, domain="int2", dtype=torch.float32
    )
    assert torch.equal(torch.tensor([3, 3, 3], dtype=torch.float32), best_combination)
    assert 37 == best_value



def test_best_only():
    spins_best_only, energy_best_only = minimize(matrix, agents=42, dtype=torch.float32)
    assert spins_best_only.shape == (3,)
    assert isinstance(energy_best_only, torch.Tensor)
    assert energy_best_only.shape == ()
    spins_all, energies_all = minimize(
        matrix, agents=42, best_only=False, dtype=torch.float32
    )
    assert spins_all.shape == (42, 3)
    assert isinstance(energies_all, torch.Tensor)
    assert energies_all.shape == (42,)
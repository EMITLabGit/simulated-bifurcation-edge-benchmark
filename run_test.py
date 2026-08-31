# Function separated from maxcut since this only runs on the jetson

import maxcut
import numpy as np
import src.simulated_bifurcation as sb
import os
import sys
import torch
import csv
import re
import pandas as pd
from tests.benchmarker import get_ram_usage_mb, measure_performance


# Added from param sweep for efficient maxcut
def evaluate_all_agents_vectorized(spin_vectors, num_nodes, adjacency_array):
    device = spin_vectors.device
    
    # Convert adjacency to tensor if needed
    if not isinstance(adjacency_array, torch.Tensor):
        adjacency_array = torch.from_numpy(adjacency_array).float().to(device)

    if spin_vectors.dim() == 1:  # Only one set of spin vectors
        spin_vectors = spin_vectors.unsqueeze(0)  # Make it (1, nodes)
    
    # Vectorized cut calculation for all agents at once
    spin_i = spin_vectors.unsqueeze(2)  # (agents, nodes, 1)
    spin_j = spin_vectors.unsqueeze(1)  # (agents, 1, nodes)
    
    # Element-wise multiply: (agents, nodes, nodes)
    spin_products = spin_i * spin_j
    
    # Cut indicator: 1 if edge is cut, 0 otherwise
    cut_indicator = (1 - spin_products) / 2
    
    # Multiply by adjacency and sum
    cut_values = (cut_indicator * adjacency_array.unsqueeze(0)).sum(dim=(1, 2)) / 2
    
    return cut_values


def testbench_maxcut(input_file, device='cpu', max_steps=10000, dtype=torch.float32, agents=1):

    num_nodes, num_edges, array = maxcut.import_maxcut(input_file)

    result, execution_time, ram_used = measure_performance(sb.minimize,
                                                           array,
                                                           domain='spin',
                                                           device=device,
                                                           max_steps=max_steps,
                                                           dtype=dtype,
                                                           agents=agents,
                                                           verbose=True
                                                           )

    spin_vector, spin_value, internal_compute_time = result
#    cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))
    print(f"Execution Time: {internal_compute_time:.6f} seconds")

    # Updated to return the internal compute time to remove all the model building from the benchmark
    return [input_file, 0, internal_compute_time, ram_used]


def find_max_agents2(input_file,
                    device='cuda',
                    max_steps=10000,
                    dtype=torch.float16,
                    max_increase=0.25):
    """
    Runs testbench_maxcut on a file to find the maximum number of agents
    before compute time exceeds 25% over baseline.
    Includes a GPU warm-up run.
    """

    # Warm-up run (ignored)
    _ = testbench_maxcut(
        input_file,
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=1
    )

    # Actual baseline run
    baseline_result = testbench_maxcut(
        input_file,
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=1
    )

    baseline_time = baseline_result[2]
    threshold_time = baseline_time * (1 + max_increase)

    max_agents = 1
    agents = 2

    while True:
        result = testbench_maxcut(
            input_file,
            device=device,
            max_steps=max_steps,
            dtype=dtype,
            agents=agents
        )

        compute_time = result[2]

        if compute_time > threshold_time:
            break

        max_agents = agents
        agents += 1

    return {
        "file_name": os.path.basename(input_file),
        "max_agents": max_agents,
        "baseline_time": baseline_time,
        "threshold_time": threshold_time
    }


def find_max_agents3(input_file,
                    device='cuda',
                    max_steps=10000,
                    dtype=torch.float16,
                    max_increase=0.25):
    """
    Finds the maximum number of agents such that compute time
    does not exceed (1 + max_increase) * baseline_time.

    Strategy:
    1. Exponential search to find an upper bound
    2. Binary search within bounds
    """

    # Warm-up run (ignored)
    _ = testbench_maxcut(
        input_file,
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=1
    )

    # Baseline
    baseline_result = testbench_maxcut(
        input_file,
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=1
    )

    baseline_time = baseline_result[2]
    threshold_time = baseline_time * (1 + max_increase)

    def exceeds_threshold(agents):
        result = testbench_maxcut(
            input_file,
            device=device,
            max_steps=max_steps,
            dtype=dtype,
            agents=agents
        )
        return result[2] > threshold_time

    # --- Step 1: Exponential search ---
    low = 1
    high = 2

    while True:
        if exceeds_threshold(high):
            break
        low = high
        high *= 2

    # Now we know:
    # low  = last good
    # high = first bad

    # --- Step 2: Binary search ---
    while low < high - 1:
        mid = (low + high) // 2

        if exceeds_threshold(mid):
            high = mid
        else:
            low = mid

    return {
        "file_name": os.path.basename(input_file),
        "max_agents": low,
        "baseline_time": baseline_time,
        "threshold_time": threshold_time
    }


def find_max_agents(input_file,
                    device='cuda',
                    max_steps=10000,
                    dtype=torch.float16,
                    max_increase=0.25):

    # Baseline
    baseline_result = testbench_maxcut(
        input_file,
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=1
    )

    baseline_time = baseline_result[2]
    threshold_time = baseline_time * (1 + max_increase)

    max_agents = 1
    agents = 2

    while True:
        result = testbench_maxcut(
            input_file,
            device=device,
            max_steps=max_steps,
            dtype=dtype,
            agents=agents
        )

        compute_time = result[2]

        if compute_time > threshold_time:
            break

        max_agents = agents
        agents += 1

    return {
        "file_name": os.path.basename(input_file),
        "max_agents": max_agents,
        "baseline_time": baseline_time,
        "threshold_time": threshold_time
    }


def testbench_maxcut_directory(dir_path, device='cpu', max_steps=10000, dtype=torch.float32):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []

    total_tests = len(input_files)
    test_number = 1
    
    for in_file in input_files:

        fully_qualified = os.path.join(dir_path, in_file)
        num_nodes, num_edges, array = maxcut.import_maxcut(fully_qualified)
        print(f"Test {test_number}/{total_tests}: Currently {device} testing {in_file}")

        result, execution_time, ram_used = measure_performance(sb.minimize,
                                                               array,
                                                               domain='spin',
                                                               device=device,
                                                               max_steps=max_steps,
                                                               dtype=dtype,
                                                               agents=1,
                                                               verbose=True,
                                                               )

        spin_vector, spin_value, internal_compute_time = result
        print(f"Execution Time: {internal_compute_time:.6f} seconds")

        # Skipping cut value for scaling test since we don't have ground truths
        # cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))
        cut_value = float(evaluate_all_agents_vectorized(spin_vector, num_nodes, array))

        # Updated to return the internal compute time to remove all the model building from the benchmark
        results.append([in_file, cut_value, internal_compute_time, ram_used])

        test_number += 1

    return results


def testbench_qubo_directory(dir_path, device='cpu', max_steps=10000, dtype=torch.float32):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []

    total_tests = len(input_files)
    test_number = 1
    
    for in_file in input_files:

        fully_qualified = os.path.join(dir_path, in_file)
        num_nodes, num_edges, array = maxcut.import_maxcut(fully_qualified)
        print(f"Test {test_number}/{total_tests}: Currently {device} testing {in_file}")


        # Convert to qubo
        array = maxcut.adjacency_to_maxcut_qubo(array)

        result, execution_time, ram_used = measure_performance(sb.minimize,
                                                               array,
                                                               domain='binary',
                                                               device=device,
                                                               max_steps=max_steps,
                                                               dtype=dtype,
                                                               agents=1,
                                                               verbose=True,
                                                               )

        spin_vector, spin_value, internal_compute_time = result
        print(f"Execution Time: {internal_compute_time:.6f} seconds")

        # Skipping cut value for scaling test since we don't have ground truths
        # cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))
        cut_value = float(spin_value * -1)

        # Updated to return the internal compute time to remove all the model building from the benchmark
        results.append([in_file, cut_value, internal_compute_time, ram_used])

        test_number += 1

    return results




def testbench_maxcut_directory_course(size, time_step_dict, convergence_dict, device='cpu', max_steps=10000, dtype=torch.float32):

    dir_path = f'MAXCUT_datasets/Course_Grain/{size}'
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []

    time_step = time_step_dict[size]

    total_tests = len(input_files)
    test_number = 1
    
    for in_file in input_files:

        steps_to_converge = convergence_dict[in_file] + 2


        fully_qualified = os.path.join(dir_path, in_file)
        num_nodes, num_edges, array = maxcut.import_maxcut(fully_qualified)
        print(f"Test {test_number}/{total_tests}: Currently {device} testing {in_file}")
        print(f"Using time step: {time_step}, Using max steps: {steps_to_converge}")

        sb.set_env(
            time_step=time_step,
            self_coupling_coefficient=0.35,
            adjacency_coupling_coefficient=0.289,
            noise=False,
        )

        result, execution_time, ram_used = measure_performance(sb.minimize,
                                                               array,
                                                               domain='spin',
                                                               device=device,
                                                               max_steps=steps_to_converge,
                                                               dtype=dtype,
                                                               agents=1,
                                                               verbose=False,
                                                               early_stopping=False
                                                               )

        spin_vector, spin_value, internal_compute_time = result
        print(f"Execution Time: {internal_compute_time:.6f} seconds")

        # Skipping cut value for scaling test since we don't have ground truths
        # cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))

        cut_value = float(evaluate_all_agents_vectorized(spin_vector, num_nodes, array))


        # Updated to return the internal compute time to remove all the model building from the benchmark
        results.append([in_file, cut_value, internal_compute_time, ram_used])

        test_number += 1

    return results


def testbench_qubo_directory_course(size, time_step_dict, convergence_dict, device='cpu', max_steps=10000, dtype=torch.float32):

    dir_path = f'MAXCUT_datasets/Course_Grain/{size}'
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []

    time_step = time_step_dict[size]

    total_tests = len(input_files)
    test_number = 1
    
    for in_file in input_files:

        steps_to_converge = convergence_dict[in_file] + 2


        fully_qualified = os.path.join(dir_path, in_file)
        num_nodes, num_edges, array = maxcut.import_maxcut(fully_qualified)
        print(f"Test {test_number}/{total_tests}: Currently {device} testing {in_file}")
        print(f"Using time step: {time_step}, Using max steps: {steps_to_converge}")

        # Convert to qubo
        array = maxcut.adjacency_to_maxcut_qubo(array)

        sb.set_env(
            time_step=time_step,
            self_coupling_coefficient=0.35,
            adjacency_coupling_coefficient=0.289,
            noise=False,
        )


        result, execution_time, ram_used = measure_performance(sb.minimize,
                                                               array,
                                                               domain='binary',
                                                               device=device,
                                                               max_steps=steps_to_converge,
                                                               dtype=dtype,
                                                               agents=1,
                                                               verbose=False,
                                                               early_stopping=False
                                                               )

        spin_vector, spin_value, internal_compute_time = result
        print(f"Execution Time: {internal_compute_time:.6f} seconds")

        # Skipping cut value for scaling test since we don't have ground truths
        # cut_value = float(maxcut.count_cut_edges(num_nodes, array, spin_vector))

        cut_value = float(spin_value * -1)

        # Updated to return the internal compute time to remove all the model building from the benchmark
        results.append([in_file, cut_value, internal_compute_time, ram_used])

        test_number += 1

    return results






# Outputs results as given by testbench maxcut directory
# In format of input file, cut value, execution time, ram used
def output_results (results, output_file):

    with open(output_file,"w+") as my_csv:
        csvWriter = csv.writer(my_csv,delimiter=',')
        csvWriter.writerows(results)


def load_convergence_parameters (dtype=torch.float32, type='maxcut'):

    try:

        data_type = 'fp32'
        if dtype == torch.float64:
            data_type = 'fp64'
        elif dtype == torch.float16:
            data_type = 'fp16'


        time_step_data_file = f'ConvergenceParameters/{data_type}_time_step_data.txt'
        convergence_file = f'ConvergenceParameters/{data_type}_{type}_convergence_result.txt'

        print(f"Using {time_step_data_file} for time steps")
        print(f"Using {convergence_file} for convergence")

        # holds batch name vs time step i.e. 'g100' : 0.9
        time_step_dict = {}
        # holds file name vs convergence i.e. 'g100_50_6000.txt' : 16
        convergence_dict = {}

        with open(time_step_data_file, 'r') as f:
            lines = f.readlines()
        
            
        # Skip header line
        for line in lines[1:]:
            parts = re.split(r'\s+', line.strip())
            if len(parts) >= 2 and parts[0]:  # Ensure we have enough columns
                try:
                    time_step_dict[parts[0]] = float(parts[1])
                except (ValueError, IndexError):
                    # Skip lines where MAXCUT value is not available
                    continue


        with open(convergence_file, 'r') as f:
            lines = f.readlines()
        
            
        # Skip header line
        for line in lines[1:]:
            parts = re.split(r'\s+', line.strip())
            if len(parts) >= 2 and parts[0]:  # Ensure we have enough columns
                try:
                    convergence_dict[parts[0]] = int(parts[1])
                except (ValueError, IndexError):
                    # Skip lines where MAXCUT value is not available
                    continue

    except Exception as e:
        print(f"Error loading data: {e}")
 
 
    return time_step_dict, convergence_dict


# For testing a single graph
# _____________________________________________________
# test_file = "MAXCUT_datasets/60-node_binary/10_density/g60_10_6000.txt"
# result1 = testbench_maxcut(test_file, device='cpu',dtype=torch.float64)
# result1 = testbench_maxcut(test_file, device='cpu',dtype=torch.float32)
# result1 = testbench_maxcut(test_file, device='cpu',dtype=torch.float16)
# result2 = testbench_maxcut(test_file, device='cuda',dtype=torch.float64)
# result2 = testbench_maxcut(test_file, device='cuda',dtype=torch.float32)
# result2 = testbench_maxcut(test_file, device='cuda',dtype=torch.float16)

#test_file = os.path.join(maxcut.MAXCUT_SCALING_DIR, "g800_50_6000.txt")
#result1 = testbench_maxcut(test_file, device='cpu')
#result2 = testbench_maxcut(test_file, device='cuda')




# For batch testing datasets made by dataset gen
# _____________________________________________________
#results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_ARBITRARY_DIR, device='cpu', max_steps=100000)
#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_ARBITRARY_DIR, device='cuda', max_steps=100000)

# output_results(results_cpu, "cpu_results_arbitrary_pc.csv")
# output_results(results_cuda, "cuda_results_arbitrary_pc.csv")




# For heavy dataset
# _____________________________________________________
#results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_HEAVY_DIR, device='cpu', max_steps=1000000)
#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_HEAVY_DIR, device='cuda', max_steps=1000000)

#output_results(results_cpu, "cpu_results_heavy_pc.csv")
#output_results(results_cuda, "cuda_results_heavy_pc.csv")



# For scaling dataset
# _____________________________________________________
#results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_SCALING_DIR, device='cpu', max_steps=1000)
#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_SCALING_DIR, device='cuda', max_steps=1000)

# output_results(results_cpu, "cpu_results_scaling_pc.csv")
# output_results(results_cuda, "cuda_results_scaling_pc.csv")

#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_SCALING_DIR, device='cuda', max_steps=1000, dtype=torch.float64)
#output_results(results_cuda, "cuda_results_scaling_pc_fp64.csv")

#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_SCALING_DIR, device='cuda', max_steps=1000, dtype=torch.float32)
#output_results(results_cuda, "cuda_results_scaling_pc_fp32.csv")



# For easy dataset
# _____________________________________________________
#results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_EASY_DIR, device='cpu', max_steps=1000)
#results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_EASY_DIR, device='cuda', max_steps=1000)

# output_results(results_cpu, "cpu_results_easy_pc.csv")
# output_results(results_cuda, "cuda_results_easy_pc.csv")




# Data types for testing
# _____________________________________________________
# dtype=torch.float32,
# dtype=torch.float16,
# dtype=torch.float8_e4m3fn,
# dtype=torch.int32,
# dtype=torch.int16,
# dtype=torch.int8,
 

# For standard dataset
# _____________________________________________________
# results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cpu', max_steps=1000, dtype=torch.float32)
# results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cuda', max_steps=1000, dtype=torch.float32)

# output_results(results_cpu, "cpu_results_standard_pc_fp32.csv")
# output_results(results_cuda, "cuda_results_standard_pc_fp32.csv")

# results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cpu', max_steps=1000, dtype=torch.float64)
# results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cuda', max_steps=1000, dtype=torch.float64)

# output_results(results_cpu, "cpu_results_standard_pc_fp64.csv")
# output_results(results_cuda, "cuda_results_standard_pc_fp64.csv")

# results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cpu', max_steps=1000, dtype=torch.float16)
# results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cuda', max_steps=1000, dtype=torch.float16)

# output_results(results_cpu, "cpu_results_standard_pc_fp16.csv")
# output_results(results_cuda, "cuda_results_standard_pc_fp16.csv")



# Not yet functional
# _____________________________________________________
# results_cpu = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cpu', max_steps=1000, dtype=torch.int8)
# results_cuda = testbench_maxcut_directory(maxcut.MAXCUT_STANDARD_DIR, device='cuda', max_steps=1000, dtype=torch.int8)

# output_results(results_cpu, "cpu_results_standard_pc_int8.csv")
# output_results(results_cuda, "cuda_results_standard_pc_int8.csv")


# For course dataset
devices = ['cpu', 'cuda']
# devices = ['cuda']
types = ['maxcut', 'qubo']
data_types = [torch.float16, torch.float32, torch.float64]

course_directory = f'MAXCUT_datasets/Course_Grain'

# for dev in devices:
# 
#     for data_type in data_types:
# 
#         data_type_string = 'fp32'
#         if data_type == torch.float64:
#             data_type_string = 'fp64'
#         elif data_type == torch.float16:
#             data_type_string = 'fp16'
# 
# 
#         maxcut_result = testbench_maxcut_directory(course_directory, device=dev, max_steps=1000, dtype=data_type)
#         output_results(maxcut_result, f"course_iter_{dev}_{data_type_string}_maxcut.csv")
# 
#         qubo_result = testbench_qubo_directory(course_directory, device=dev, max_steps=1000, dtype=data_type)
#         output_results(qubo_result, f"course_iter_{dev}_{data_type_string}_qubo.csv")
 

data_types = [torch.float16, torch.float32, torch.float64]


size_groups = ['g100', 'g500', 'g1000', 'g1500', 'g2000', 'g2500', 'g3000', 'g3500', 'g4000', 'g4500']

# for dev in devices:
# 
#     for data_type in data_types:
# 
#         for type in types:
# 
#             time_step_dict, convergence_dict = load_convergence_parameters (dtype=data_type, type=type)
# 
#             final_result = []
# 
#             for size in size_groups:
# 
#                 if type == 'maxcut':
#                     current_res = testbench_maxcut_directory_course(size, time_step_dict, convergence_dict, device=dev, max_steps=10000, dtype=data_type)
#                 else:
#                     current_res = testbench_qubo_directory_course(size, time_step_dict, convergence_dict, device=dev, max_steps=10000, dtype=data_type)
# 
#                 final_result += current_res
# 
#             data_type_string = 'fp32'
#             if data_type == torch.float64:
#                 data_type_string = 'fp64'
#             elif data_type == torch.float16:
#                 data_type_string = 'fp16'
# 
# 
#             output_results(final_result, f"course_results_{dev}_{data_type_string}_{type}.csv")




size_groups = [
#    'g100', 'g500',
#    'g1000', 'g1500',
#    'g2000', 'g2500' ,
#    'g3000', 'g3500',
    'g4000', 'g4500'
]


final_results = []

for size_group in size_groups:

    dir_path = os.path.join(course_directory, size_group)

    input_files = [
        f for f in os.listdir(dir_path)
        if os.path.isfile(os.path.join(dir_path, f))
    ]

    total_tests = len(input_files)

    for test_number, input_file in enumerate(input_files, start=1):

        full_path = os.path.join(dir_path, input_file)

        print(
            f"Test {test_number}/{total_tests}: "
            f"Finding max agents for {input_file}"
        )

        summary = find_max_agents3(
            full_path,
            device='cuda',
            max_steps=1000,
            dtype=torch.float16
        )

        summary["size_group"] = size_group

        final_results.append(summary)

df = pd.DataFrame(final_results)

df.to_csv(
    "course_results_cuda_fp16_maxcut_max_agents_4.csv",
    index=False
)

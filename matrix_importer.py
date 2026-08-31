import numpy as np
import pandas as pd
import csv

def import_matrix(file_name):
    with open(file_name) as file:
        # Remove empty lines and strip whitespace
        lines = [line.strip() for line in file if line.strip()]

    first_line = lines[0].split()

    # Detect format based on the number of entries in the first line
    if len(first_line) == 2:
        # ---- Format 1: Edge list format ----
        num_nodes = int(first_line[0])
        num_edges = int(first_line[1])

        array = np.zeros((num_nodes, num_nodes), dtype=float)
        
        for line in lines[1:num_edges + 1]:
            start_node, end_node, weight = line.split()
            start_node = int(start_node) - 1
            end_node = int(end_node) - 1
            weight = float(weight)
            
            array[start_node, end_node] = weight
            array[end_node, start_node] = weight

    elif len(first_line) == 1:
        # ---- Format 2: Full matrix format ----
        num_nodes = int(first_line[0])
        num_edges = None  # Not applicable for this format
        
        data = []
        for line in lines[1:]:
            row = [float(x) for x in line.split()]
            data.append(row)

        array = np.array(data, dtype=float)
        if array.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"Matrix size {array.shape} does not match expected ({num_nodes}, {num_nodes})"
            )

    else:
        raise ValueError("Unrecognized file format for matrix import.")

    return num_nodes, num_edges, array


def load_results (file_name, sheet_name=0, numeric_only=False, include_headers=False):

    # Load the sheet into a DataFrame
    df = pd.read_excel(file_name, sheet_name=sheet_name)

    # Optionally select only numeric columns
    if numeric_only:
        df = df.select_dtypes(include=["number"])

    # Convert to numpy array
    array_2d = df.to_numpy()

    # Return headers if requested
    if include_headers:
        headers = df.columns.to_list()
        return headers, array_2d
    else:
        return array_2d


def import_benchmark_results(benchmark_results):

    data = []
    with open(benchmark_results, newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if not row:
                continue
                
            # Keep test_name as string
            test_name = row[0]
            
            # Extract nodes, density, seed from test_name
            try:
                base_name = test_name.replace('.txt', '')
                parts = base_name.split('_')
                nodes = int(parts[0][1:])   # remove leading 'g'
                density = int(parts[1])
                seed = int(parts[2])
            except Exception as e:
                raise ValueError(f"Cannot parse test_name '{test_name}': {e}")
            
            # Convert numeric columns to float
            cutsize = float(row[1])
            compute_time = float(row[2])\

            try:
                ram_utilization = float(row[3])
            except Exception as e:
                ram_utilization = 0.0

            # Append row to data
            data.append([test_name, nodes, density, seed, cutsize, compute_time, ram_utilization])

    return data


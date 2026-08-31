import numpy as np
import src.simulated_bifurcation as sb
import os
import generate_graph


def import_maxcut (file_name):

    with open(file_name) as file:
        lines = file.readlines()

        num_nodes = int(lines[0].split(" ")[0])
        num_edges = int(lines[0].split(" ")[1])

        array = np.zeros((num_nodes, num_nodes)).astype("float")
        
        for i in range(1, num_edges + 1):

            start_node = int(lines[i].split(" ")[0]) - 1
            end_node = int(lines[i].split(" ")[1]) - 1
            weight = float(lines[i].split(" ")[2])
            
            array[start_node][end_node] = weight
            array[end_node][start_node] = weight

        return num_nodes, num_edges, array


def adjacency_to_maxcut_qubo(A):
    """
    Transforms an adjacency matrix into a QUBO matrix for Max-Cut.
    
    Args:
        A (np.ndarray): n x n adjacency matrix.
    Returns:
        Q (np.ndarray): n x n upper triangular QUBO matrix.
    """
    A = np.array(A)
    n = A.shape[0]
    
    # Initialize an empty QUBO matrix
    Q = np.zeros((n, n))
    
    # 1. Set Diagonal: Q_ii = -degree of node i
    # The degree is the sum of edges connected to node i
    degrees = np.sum(A, axis=1)
    np.fill_diagonal(Q, -degrees)
    
    # 2. Set Off-Diagonal: Q_ij = 2 * A_ij for i < j
    # This creates the upper triangular form used by most solvers
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] = 2 * A[i, j]
            
    return Q

def visualize_adjacency (adjacency_matrix):
    G = nx.from_numpy_array(adjacency_matrix)

    nx.draw(G, with_labels=True)

def init_maxcut (num_nodes, num_edges, array):

    initial_array = np.zeros(num_nodes).astype('float')

    for i in range(num_nodes):
        initial_array[i] = 1.0 if np.random.uniform(-1, 1) > 0 else -1.0

    return initial_array


def count_cut_edges (num_nodes, adj_arr, state_vector):

    ising_energy = 0.0
    
    for i in range(num_nodes):
        for j in range(num_nodes):
            ising_energy += adj_arr[i][j] * (1 - state_vector[i] * state_vector[j]) / 2

    return ising_energy / 2


def sb_iterate (state_vector, adj_arr, alpha, beta, noise):

    resultant = alpha * state_vector - beta * adj_arr@state_vector + noise

    total_bit_flips = 0

    for i in range(len(state_vector)):
        updated_value = 1.0 if resultant[i] >= 0 else -1.0
        
        if (updated_value != state_vector[i]):
            #print(f"Bit flip on node {i}")
            total_bit_flips += 1
            
        state_vector[i] = updated_value

    #print(total_bit_flips)
    
    return state_vector.copy(), total_bit_flips



def sb_maxcut (num_nodes, num_edges, adj_arr, iterations, alpha, beta):
    # Randomly initialize first cut
    initial_array = init_maxcut(num_nodes, num_edges, adj_arr)

    # Keep track of state vectors at each stage
    state_vector_updates = []
    state_vector_updates.append(initial_array.copy())

    # keep track of bit flips at each iteration
    bit_flips = []

    # keep track of the number of edges cut at each iteration of the state vector
    total_cut = []
    total_cut.append(count_cut_edges(num_nodes, adj_arr, initial_array))

    running_array = initial_array

    for i in range(iterations):
        # creating a random decaying noise as iterations go on
        noise = np.random.uniform(-1, 1, num_nodes) / (i + 1)

        # run an iteration
        running_array, bit = sb_iterate(running_array, adj_arr, alpha, beta, noise)

        # save new state, bit flips, and the new cut number
        state_vector_updates.append(running_array.copy())
        bit_flips.append(bit)
        total_cut.append(count_cut_edges(num_nodes, adj_arr, running_array))

    print(f"Maxcut after {iterations} iterations: {total_cut[-1]}") 
    
    return state_vector_updates, bit_flips, total_cut

# Self made run
def run_maxcut(file_name, iterations, alpha, beta):
    num_nodes, num_edges, array = import_maxcut (file_name)
    states, bit_flips, ising_energy = sb_maxcut (num_nodes, num_edges, array, iterations, alpha, beta)

    total_cut = ising_energy[-1]
    final_state = states[-1]

    if total_cut == 0:
        print("Degenerate output")

    return final_state, total_cut

# device 'cpu' and 'cuda' for gpu
def run_maxcut_directory(dir_path, device='cpu', max_steps=10000):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]

    input_file_qualified_path = [os.path.join(dir_path, f) for f in input_files]

    results = []
    
    for in_file in input_files:

        fully_qualified = os.path.join(dir_path, in_file)
        num_nodes, num_edges, array = import_maxcut(fully_qualified)
        spin_vector, spin_value = sb.minimize(array, domain='spin', device=device, max_steps=max_steps)
        cut_value = float(count_cut_edges(num_nodes, array, spin_vector))

        results.append([in_file, cut_value])

    return results


def run_maxcut_directories(dir_list, device='cpu', max_steps=10000):

    result = []
    
    for directory in dir_list:
        print(directory)
        directory_result = run_maxcut_directory(directory, device, max_steps)
        result = result + directory_result

    return result

def compare_results(results, ground_truth):
    # results: should come from run_maxcut_directory()
    # ground_truth: should come from load_results()

    comparisons = []
    worst_percent_error = 0
    worst_test = None

    for name_txt, found_value in results:
        name = name_txt.replace(".txt", "")

        # Find matching row in ground truth (column 0 = name)
        match = next((row for row in ground_truth if str(row[0]) == name), None)

        if match is None:
            true_value = None
            status = "missing_in_ground_truth"
            diff = None
            percent_error = None
        else:
            true_value = float(match[6])  # column 6 = MAXCUT
            diff = found_value - true_value

            if np.isclose(found_value, true_value):
                status = "match"
                percent_error = 0
            else:
                status = "mismatch"
                percent_error = abs(diff) / true_value * 100
                better = "result" if found_value > true_value else "ground_truth"
                print(f"Discrepancy in {name}: {better} performed better "
                      f"({found_value} vs {true_value}), percent error = {percent_error:.2f}%")

                if percent_error > worst_percent_error:
                    worst_percent_error = percent_error
                    worst_test = name

        comparisons.append({
            "Name": name,
            "Found": found_value,
            "True": true_value,
            "Difference": diff,
            "Percent_Error": percent_error,
            "Status": status
        })

    total = len(comparisons)
    matches = sum(1 for c in comparisons if c["Status"] == "match")
    mismatches = sum(1 for c in comparisons if c["Status"] == "mismatch")
    missing = sum(1 for c in comparisons if c["Status"] == "missing_in_ground_truth")

    summary = {
        "total": total,
        "matches": matches,
        "mismatches": mismatches,
        "missing": missing,
        "accuracy": matches / total if total else 0,
        "worst_percent_error": worst_percent_error,
        "worst_test": worst_test
    }

    if worst_test is not None:
        print(f"\nWorst percent error: {worst_percent_error:.2f}% in test '{worst_test}'")

    return comparisons, summary

# For storing arbitrary custom tests

# Base path for all datasets
MAXCUT_DATASET_DIR = "MAXCUT_datasets"
# An arbitrary collection for testing
MAXCUT_ARBITRARY_DIR = "MAXCUT_datasets/Arbitrary"

# An heavy set of tests (takes a long time) including 100-200 nodes at 10-90 density for 6000-6009 seeds
# Useful for characterizing changes with density and node count at a fine grain level
MAXCUT_HEAVY_DIR = "MAXCUT_datasets/Heavy"

# A set of tests that scale from 50 nodes to 1000 nodes with 50% density and a single seed (6000)
# Useful for characterizing the scaling with higher nodes independent of density
MAXCUT_SCALING_DIR = "MAXCUT_datasets/Iteration_Scaling"

# A set of tests that scale from 1 nodes to 10 nodes with 10-90 density and a single seed (6000)
# Useful for characterizing the constant compute time (such as setup) for arbitrary small graphs
MAXCUT_EASY_DIR = "MAXCUT_datasets/Easy"

# A set of tests with 50% density and seed=6000 for varying node ranges covering "standard operation"
MAXCUT_STANDARD_DIR = "MAXCUT_datasets/Standard"

# generates
def dataset_gen (nodes, density, seed, path=MAXCUT_ARBITRARY_DIR):

    for node in nodes:
        for den in density:
            for s in seed:
                generate_graph.run_rudy(node, den, s, path=path)
    
# generates and runs a custom test
def run_custom_test (nodes, density, seed, device='cpu', max_steps=10000):

    generate_graph.run_rudy(nodes, density, seed, path=MAXCUT_ARBITRARY_DIR)
    output_file = os.path.join(MAXCUT_ARBITRARY_DIR, f"g{nodes}_{density}_{seed}.txt")
    
    num_nodes, num_edges, array = import_maxcut(output_file)
    spin_vector, spin_value = sb.minimize(array, domain='spin', device=device, max_steps=max_steps)
    cut_value = float(count_cut_edges(num_nodes, array, spin_vector))

    return [f"g{nodes}_{density}_{seed}.txt", cut_value]

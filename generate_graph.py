import argparse
import subprocess
import os
import sys

# path to rudy
RUDY_PATH = r"MAXCUT_datasets\Graph_Generation_Process\rudy.d\rudy.exe"

if sys.platform == "linux":
    RUDY_PATH = r"./MAXCUT_datasets/Graph_Generation_Process/rudy.d/rudy"

def run_rudy(nodes, density, seed, path=''):
    # Format the output file name
    output_file = os.path.join(path, f"g{nodes}_{density}_{seed}.txt")
    
    # Construct the rudy command
    command = f'"{RUDY_PATH}" -rnd_graph {nodes} {density} {seed} > {output_file}'
    
    # Run the command using subprocess
    try:
        subprocess.run(command, shell=True, check=True)
        print(f"Generated graph. Output written to {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error occurred while running command: {e}")

if __name__ == "__main__":
    # Set up argument parsing
    parser = argparse.ArgumentParser(
        description="Wrapper script for running rudy.exe with specified parameters."
    )
    parser.add_argument("-n", "--nodes", type=int, required=True, help="Number of nodes (integer)")
    parser.add_argument("-d", "--density", type=float, required=True, help="Graph density (double between 0 and 100)")
    parser.add_argument("-s", "--seed", type=int, required=True, help="Random seed (integer)")

    # Parse arguments
    args = parser.parse_args()

    # Check if density is within the 0-100 range
    if not (0 <= args.density <= 100):
        print(f"Error: density must be between 0 and 100.")
    elif not os.path.exists(RUDY_PATH):
        print(f"Error: Rudy executable not found at {RUDY_PATH}")
    else:
        run_rudy(args.nodes, args.density, args.seed)

import maxcut
import numpy as np
import src.simulated_bifurcation as sb
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import pandas as pd
import os
import json
import sys
import logging
import re
import tabulate

def load_ground_truth_from_summary(summary_file='Dataset_Summary.txt'):
    """
    Load ground truth MAXCUT values from the dataset summary file.
    
    Returns:
        dict: Mapping from filename (without extension) to ground truth cut value
    """
    ground_truth = {}
    
    if not os.path.exists(summary_file):
        print(f"Warning: Ground truth file '{summary_file}' not found.")
        return ground_truth
    
    try:
        with open(summary_file, 'r') as f:
            lines = f.readlines()
            
        # Skip header line
        for line in lines[1:]:
#            parts = line.strip().split('\t')
            parts = re.split(r'\s+', line.strip())
            if len(parts) >= 7 and parts[0]:  # Ensure we have enough columns
                filename = parts[0]  # e.g., "g60_10_6000"
                try:
                    maxcut_value = int(float(parts[6]))  # MAXCUT column
                    ground_truth[filename] = maxcut_value
                except (ValueError, IndexError):
                    # Skip lines where MAXCUT value is not available
                    continue
        
        print(f"Loaded ground truth for {len(ground_truth)} datasets")
        
    except Exception as e:
        print(f"Error loading ground truth: {e}")
    
    return ground_truth


def evaluate_all_agents_vectorized(spin_vectors, num_nodes, adjacency_array):
    device = spin_vectors.device
    
    # Convert adjacency to tensor if needed
    if not isinstance(adjacency_array, torch.Tensor):
        adjacency_array = torch.from_numpy(adjacency_array).float().to(device)
    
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


def run_experiment_agent_analysis(
    input_file, 
    device, 
    max_steps, 
    alpha, 
    beta, 
    zeta0, 
    agents,
    time_step=0.01,
    dtype=torch.float32,
    tolerance_percentages=[0, 1, 2, 5, 10],
    ground_truth=None
):
    num_nodes, num_edges, array = maxcut.import_maxcut(input_file)
    
    # Set environment parameters
    sb.set_env(
        time_step=time_step,
        self_coupling_coefficient=alpha,
        adjacency_coupling_coefficient=beta,
        noise=True,
        zeta0=zeta0,
        noise_profile="linear",
        decay_steps=4,
        decay_stride=4,
        reset_period=16,
        zeta_min=0.00,
    )
    
    # Run optimization - get ALL agents, NO early stopping needed
    all_spin_vectors, all_spin_values, num_bifurcated = sb.minimize(
        array,
        domain='spin',
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=agents,
        verbose=False,
        early_stopping=False,
        best_only=False
    )
    
    # Evaluate all agents efficiently
    all_cut_values = evaluate_all_agents_vectorized(all_spin_vectors, num_nodes, array)
    
    # Convert to numpy for analysis
    cut_values_np = all_cut_values.cpu().numpy()
    
    # Basic statistics
    best_cut_found = float(cut_values_np.max())
    worst_cut = float(cut_values_np.min())
    mean_cut = float(cut_values_np.mean())
    median_cut = float(np.median(cut_values_np))
    std_cut = float(cut_values_np.std())
    
    # Determine reference value for comparison
    # Use ground truth if available, otherwise use best cut found
    if ground_truth is not None:
        reference_cut = ground_truth
        using_ground_truth = True
    else:
        reference_cut = best_cut_found
        using_ground_truth = False
    
    # Count agents at exact optimal solution (reference)
    if reference_cut == 0.0:
        exact_optimal_agents = 0
    else: 
        exact_optimal_agents = int(np.sum(cut_values_np == reference_cut))
    exact_optimal_rate = exact_optimal_agents / agents
    
    # Count agents within different tolerance levels (relative to reference)
    tolerance_results = {}
    for tol_pct in tolerance_percentages:
        threshold = reference_cut * (1 - tol_pct / 100.0)
        if reference_cut == 0:
            agents_within = 0
        else:
            agents_within = int(np.sum(cut_values_np >= threshold))
        rate_within = agents_within / agents
        tolerance_results[f'within_{tol_pct}pct'] = {
            'count': agents_within,
            'rate': rate_within,
            'threshold': threshold
        }
    
    # Count unique solutions found
    unique_cuts = len(np.unique(cut_values_np))
    
    # Quality metric: exact_optimal_rate * best_cut_found
    # Note: This uses best_cut_found, not reference, to reward finding better solutions
    quality_metric = exact_optimal_rate * best_cut_found
    
    # Gap to ground truth (if available)
    gap_to_ground_truth = None
    gap_percentage = None
    if using_ground_truth:
        gap_to_ground_truth = ground_truth - best_cut_found
        gap_percentage = (gap_to_ground_truth / ground_truth) * 100 if ground_truth > 0 else 0
    
    result = {
        'time_step':time_step,
        'alpha': alpha,
        'beta': beta,
        'zeta0': zeta0,
        'num_agents': agents,
        'best_cut_found': best_cut_found,
        'worst_cut': worst_cut,
        'mean_cut': mean_cut,
        'median_cut': median_cut,
        'std_cut': std_cut,
        'exact_optimal_agents': exact_optimal_agents,
        'exact_optimal_rate': exact_optimal_rate,
        'unique_solutions': unique_cuts,
        'quality_metric': quality_metric,
        'using_ground_truth': using_ground_truth,
        'reference_cut': reference_cut,
        'ground_truth': ground_truth if using_ground_truth else None,
        'gap_to_ground_truth': gap_to_ground_truth,
        'gap_percentage': gap_percentage
    }
    
    # Add tolerance results to the dictionary
    for tol_pct in tolerance_percentages:
        result[f'agents_within_{tol_pct}pct'] = tolerance_results[f'within_{tol_pct}pct']['count']
        result[f'rate_within_{tol_pct}pct'] = tolerance_results[f'within_{tol_pct}pct']['rate']
    
    return result


def run_experiment_agent_analysis_qubo(
    input_file, 
    device, 
    max_steps, 
    alpha, 
    beta, 
    zeta0, 
    agents,
    time_step=0.01,
    dtype=torch.float32,
    tolerance_percentages=[0, 1, 2, 5, 10],
    ground_truth=None
):
    num_nodes, num_edges, array = maxcut.import_maxcut(input_file)

    # Transform matrix to qubo matrix

    array = maxcut.adjacency_to_maxcut_qubo(array)
    
    # Set environment parameters
    sb.set_env(
        time_step=time_step,
        self_coupling_coefficient=alpha,
        adjacency_coupling_coefficient=beta,
        noise=True,
        zeta0=zeta0,
        noise_profile="linear",
        decay_steps=4,
        decay_stride=4,
        reset_period=16,
        zeta_min=0.00,
    )
    
    # Run optimization - get ALL agents, NO early stopping needed
    all_spin_vectors, all_spin_values, num_bifurcated = sb.minimize(
        array,
        domain='binary',
        device=device,
        max_steps=max_steps,
        dtype=dtype,
        agents=agents,
        verbose=False,
        early_stopping=False,
        best_only=False
    )

    # Evaluate all agents efficiently (qubo is just multiplying all the cut values by -1
    all_cut_values = all_spin_values * -1
    
    # Convert to numpy for analysis
    cut_values_np = all_cut_values.cpu().numpy()
    
    # Basic statistics
    best_cut_found = float(cut_values_np.max())
    worst_cut = float(cut_values_np.min())
    mean_cut = float(cut_values_np.mean())
    median_cut = float(np.median(cut_values_np))
    std_cut = float(cut_values_np.std())
    
    # Determine reference value for comparison
    # Use ground truth if available, otherwise use best cut found
    if ground_truth is not None:
        reference_cut = ground_truth
        using_ground_truth = True
    else:
        reference_cut = best_cut_found
        using_ground_truth = False
    
    # Count agents at exact optimal solution (reference)
    if reference_cut == 0.0:
        exact_optimal_agents = 0
    else: 
        exact_optimal_agents = int(np.sum(cut_values_np == reference_cut))
    exact_optimal_rate = exact_optimal_agents / agents
    
    # Count agents within different tolerance levels (relative to reference)
    tolerance_results = {}
    for tol_pct in tolerance_percentages:
        threshold = reference_cut * (1 - tol_pct / 100.0)
        if reference_cut == 0:
            agents_within = 0
        else:
            agents_within = int(np.sum(cut_values_np >= threshold))
        rate_within = agents_within / agents
        tolerance_results[f'within_{tol_pct}pct'] = {
            'count': agents_within,
            'rate': rate_within,
            'threshold': threshold
        }
    
    # Count unique solutions found
    unique_cuts = len(np.unique(cut_values_np))
    
    # Quality metric: exact_optimal_rate * best_cut_found
    # Note: This uses best_cut_found, not reference, to reward finding better solutions
    quality_metric = exact_optimal_rate * best_cut_found
    
    # Gap to ground truth (if available)
    gap_to_ground_truth = None
    gap_percentage = None
    if using_ground_truth:
        gap_to_ground_truth = ground_truth - best_cut_found
        gap_percentage = (gap_to_ground_truth / ground_truth) * 100 if ground_truth > 0 else 0
    
    result = {
        'time_step':time_step,
        'alpha': alpha,
        'beta': beta,
        'zeta0': zeta0,
        'num_agents': agents,
        'best_cut_found': best_cut_found,
        'worst_cut': worst_cut,
        'mean_cut': mean_cut,
        'median_cut': median_cut,
        'std_cut': std_cut,
        'exact_optimal_agents': exact_optimal_agents,
        'exact_optimal_rate': exact_optimal_rate,
        'unique_solutions': unique_cuts,
        'quality_metric': quality_metric,
        'using_ground_truth': using_ground_truth,
        'reference_cut': reference_cut,
        'ground_truth': ground_truth if using_ground_truth else None,
        'gap_to_ground_truth': gap_to_ground_truth,
        'gap_percentage': gap_percentage
    }
    
    # Add tolerance results to the dictionary
    for tol_pct in tolerance_percentages:
        result[f'agents_within_{tol_pct}pct'] = tolerance_results[f'within_{tol_pct}pct']['count']
        result[f'rate_within_{tol_pct}pct'] = tolerance_results[f'within_{tol_pct}pct']['rate']
    
    return result





def parameter_sweep_4d_agent_analysis(
    input_file,
    time_step_range,
    alpha_range,
    beta_range,
    zeta0_range,
    device='cpu',
    max_steps=127,
    agents=128,
    tolerance_percentages=[0, 1, 2, 5, 10],
    output_dir='./sweep_results_4d',
    density=None,
    num_nodes=None,
    seed=None,
    ground_truth_dict=None,
    type='MAXCUT',
    dtype=torch.float32
):
    """
    Perform 4D parameter sweep with agent-level analysis.
    
    Returns multiple 4D arrays for different metrics.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get ground truth for this specific file
    filename_stem = Path(input_file).stem
    ground_truth = ground_truth_dict.get(filename_stem) if ground_truth_dict else None
    
    # 4D storage — axes: (time_step, zeta0, beta, alpha)
    shape = (len(time_step_range), len(zeta0_range), len(beta_range), len(alpha_range))
    
    exact_optimal_rates_4d = np.zeros(shape)
    best_cuts_4d = np.zeros(shape)
    mean_cuts_4d = np.zeros(shape)
    std_cuts_4d = np.zeros(shape)
    quality_metrics_4d = np.zeros(shape)
    gap_to_ground_truth_4d = np.zeros(shape) if ground_truth else None
    
    # Storage for tolerance-based rates
    tolerance_rates_4d = {}
    for tol_pct in tolerance_percentages:
        tolerance_rates_4d[f'rate_within_{tol_pct}pct'] = np.zeros(shape)
    
    detailed_results = []
    
    total_experiments = len(alpha_range) * len(beta_range) * len(zeta0_range) * len(time_step_range)

    try:
        with open(output_path / f'{filename_stem}_param_setup.txt', 'w') as f:
            print(f"3D Agent-Level Parameter Sweep Configuration:", file=f)
            print(f"  Dataset: {filename_stem}", file=f)
            print(f"  Ground Truth: {ground_truth if ground_truth else 'Not available (using best found)'}", file=f)
            print(f"  Time Step: {time_step_range[0]:.4f} to {time_step_range[-1]:.4f} ({len(time_step_range)} points)", file=f)
            print(f"  Alpha: {alpha_range[0]:.4f} to {alpha_range[-1]:.4f} ({len(alpha_range)} points)", file=f)
            print(f"  Beta:  {beta_range[0]:.4f} to {beta_range[-1]:.4f} ({len(beta_range)} points)", file=f)
            print(f"  Zeta0: {zeta0_range[0]:.4f} to {zeta0_range[-1]:.4f} ({len(zeta0_range)} points)", file=f)
            print(f"  Tolerance levels: {tolerance_percentages}%", file=f)
            print(f"  Total experiments: {total_experiments}", file=f)
            print(f"  Agents per experiment: {agents}", file=f)
            print(f"  Total agent evaluations: {total_experiments * agents:,}", file=f)
            print(f"  Device: {device}", file=f)

    except IOError as e:
        print(f"An I/O error occurred: {e}")

    print(f"3D Agent-Level Parameter Sweep Configuration:")
    print(f"  Dataset: {filename_stem}")
    print(f"  Ground Truth: {ground_truth if ground_truth else 'Not available (using best found)'}")
    print(f"  Time Step: {time_step_range[0]:.4f} to {time_step_range[-1]:.4f} ({len(time_step_range)} points)")
    print(f"  Alpha: {alpha_range[0]:.4f} to {alpha_range[-1]:.4f} ({len(alpha_range)} points)")
    print(f"  Beta:  {beta_range[0]:.4f} to {beta_range[-1]:.4f} ({len(beta_range)} points)")
    print(f"  Zeta0: {zeta0_range[0]:.4f} to {zeta0_range[-1]:.4f} ({len(zeta0_range)} points)")
    print(f"  Tolerance levels: {tolerance_percentages}%")
    print(f"  Total experiments: {total_experiments}")
    print(f"  Agents per experiment: {agents}")
    print(f"  Total agent evaluations: {total_experiments * agents:,}")
    print(f"  Device: {device}")
    print()





    with tqdm(total=total_experiments, desc="4D Agent-Level Sweep") as pbar:
        for l, time_step in enumerate(time_step_range): 
            for k, zeta0 in enumerate(zeta0_range):
                for j, beta in enumerate(beta_range):
                    for i, alpha in enumerate(alpha_range):

                        if type == 'MAXCUT':
                            result = run_experiment_agent_analysis(
                                input_file, device, max_steps, alpha, beta, zeta0,
                                agents, time_step, dtype, tolerance_percentages, ground_truth
                            )
                        else:
                            result = run_experiment_agent_analysis_qubo(
                                input_file, device, max_steps, alpha, beta, zeta0,
                                agents, time_step, dtype, tolerance_percentages, ground_truth
                            )

                        exact_optimal_rates_4d[l, k, j, i] = result['exact_optimal_rate']
                        best_cuts_4d[l, k, j, i] = result['best_cut_found']
                        mean_cuts_4d[l, k, j, i] = result['mean_cut']
                        std_cuts_4d[l, k, j, i] = result['std_cut']
                        quality_metrics_4d[l, k, j, i] = result['quality_metric']
                        
                        if gap_to_ground_truth_4d is not None and result['gap_to_ground_truth'] is not None:
                            gap_to_ground_truth_4d[l, k, j, i] = result['gap_to_ground_truth']

                        for tol_pct in tolerance_percentages:
                            tolerance_rates_4d[f'rate_within_{tol_pct}pct'][l, k, j, i] = result[f'rate_within_{tol_pct}pct']
        
                        detailed_results.append(result)
                        
                        # Update progress bar
                        postfix_dict = {
                            'Δt': f'{time_step:.3f}',
                            'α': f'{alpha:.3f}',
                            'β': f'{beta:.3f}',
                            'ζ': f'{zeta0:.3f}',
                            'Exact%': f'{result["exact_optimal_rate"]:.1%}',
                            '5%tol': f'{result["rate_within_5pct"]:.1%}',
                            'BC': f'{result["best_cut_found"]:.0f}'
                        }
                        if ground_truth:
                            postfix_dict['Gap'] = f'{result["gap_to_ground_truth"]:.0f}'
                        pbar.set_postfix(postfix_dict)
                        pbar.update(1)
    
    csv_file = output_path / f'agent_analysis_{density}_{num_nodes}_{seed}.csv'
    
    df = pd.DataFrame(detailed_results)
    df.to_csv(csv_file, index=False)
    print(f"\nResults saved to: {csv_file}")
    
    results_dict = {
        'exact_optimal_rates': exact_optimal_rates_4d,
        'best_cuts': best_cuts_4d,
        'mean_cuts': mean_cuts_4d,
        'std_cuts': std_cuts_4d,
        'quality_metrics': quality_metrics_4d,
        'detailed_results': detailed_results,
        'ground_truth': ground_truth,
        'using_ground_truth': ground_truth is not None
    }
    
    if gap_to_ground_truth_4d is not None:
        results_dict['gap_to_ground_truth'] = gap_to_ground_truth_4d
    
    results_dict.update(tolerance_rates_4d)
    
    return results_dict


def create_tolerance_comparison_heatmaps(
    results_dict,
    time_step_range,
    alpha_range,
    beta_range,
    zeta0_range,
    tolerance_percentages,
    density,
    output_file=None
):
    """
    Create comparison heatmaps showing different tolerance levels.
    4D array shape: (time_step, zeta0, beta, alpha).
    Each panel shows beta vs alpha, averaged over time_step and zeta0.
    """
    n_tolerances = len(tolerance_percentages)
    
    ncols = min(3, n_tolerances)
    nrows = (n_tolerances + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 5*nrows))
    if n_tolerances == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    gt_text = ""
    if results_dict.get('using_ground_truth', False):
        gt_text = f"\n(Comparing against ground truth: {results_dict['ground_truth']})"
    else:
        gt_text = "\n(Comparing against best found in each parameter set)"
    
    for idx, tol_pct in enumerate(tolerance_percentages):
        ax = axes[idx]
        
        # Average over time_step (axis 0) and zeta0 (axis 1) → shape (beta, alpha)
        data = results_dict[f'rate_within_{tol_pct}pct'].mean(axis=(0, 1))
        
        sns.heatmap(
            data,
            xticklabels=[f'{a:.2f}' for a in alpha_range],
            yticklabels=[f'{b:.3f}' for b in beta_range],
            cmap='RdYlGn',
            vmin=0,
            vmax=1,
            cbar_kws={'label': f'Rate within {tol_pct}%'},
            ax=ax,
            annot=False,
            linewidths=0
        )
        
        ax.set_title(f'Agents within {tol_pct}% of Reference\n(averaged over Δt and ζ₀)', 
                    fontsize=11, fontweight='bold')
        ax.set_xlabel('Alpha (α)', fontsize=10)
        ax.set_ylabel('Beta (β)', fontsize=10)
    
    for idx in range(n_tolerances, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle(f'Solution Quality at Different Tolerances (Density: {density}){gt_text}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Tolerance comparison saved: {output_file}")
    else:
        plt.show()
    
    plt.close()


def create_comparison_heatmaps(
    results_dict,
    time_step_range,
    alpha_range,
    beta_range,
    zeta0_range,
    density,
    output_file=None
):
    """
    Create 2x2 comparison heatmaps showing key metrics.
    4D array shape: (time_step, zeta0, beta, alpha).
    Each panel shows beta vs alpha, averaged over time_step and zeta0.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    has_ground_truth = 'gap_to_ground_truth' in results_dict
    
    if has_ground_truth:
        metrics = [
            ('exact_optimal_rates', 'Exact Optimal Rate\n(% agents finding reference cut)', 'RdYlGn', (0, 1)),
            ('rate_within_5pct', 'Near-Optimal Rate\n(% agents within 5% of reference)', 'RdYlGn', (0, 1)),
            ('gap_to_ground_truth', 'Gap to Ground Truth\n(Ground Truth - Best Found)', 'RdYlBu_r', None),
            ('std_cuts', 'Solution Consistency\n(Std Dev of Cut Values)', 'plasma', None)
        ]
    else:
        metrics = [
            ('exact_optimal_rates', 'Exact Optimal Rate\n(% agents finding best cut)', 'RdYlGn', (0, 1)),
            ('rate_within_5pct', 'Near-Optimal Rate\n(% agents within 5% of best)', 'RdYlGn', (0, 1)),
            ('best_cuts', 'Best Cut Value Found', 'viridis', None),
            ('std_cuts', 'Solution Consistency\n(Std Dev of Cut Values)', 'plasma', None)
        ]
    
    for idx, (metric_key, title, cmap, vrange) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        
        # Average over time_step (axis 0) and zeta0 (axis 1) → (beta, alpha)
        data = results_dict[metric_key].mean(axis=(0, 1))
        
        if vrange is None:
            vmin, vmax = data.min(), data.max()
        else:
            vmin, vmax = vrange
        
        sns.heatmap(
            data,
            xticklabels=[f'{a:.2f}' for a in alpha_range],
            yticklabels=[f'{b:.3f}' for b in beta_range],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
            annot=False,
            linewidths=0
        )
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Alpha (α)', fontsize=11)
        ax.set_ylabel('Beta (β)', fontsize=11)
    
    gt_text = ""
    if results_dict.get('using_ground_truth', False):
        gt_text = f"\n(Using ground truth: {results_dict['ground_truth']})"
    
    plt.suptitle(f'Agent-Level Solution Quality Metrics (Density: {density}){gt_text}\n(averaged over Δt and ζ₀)', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Comparison heatmaps saved: {output_file}")
    else:
        plt.show()
    
    plt.close()


def print_agent_analysis(results_dict, time_step_range, alpha_range, beta_range, zeta0_range, tolerance_percentages, file_out):
    """Print detailed agent-level analysis."""

    try:
        with open(file_out, 'w') as f:

            print("\n" + "="*70, file=f)
            print("AGENT-LEVEL SOLUTION QUALITY ANALYSIS", file=f)
            print("="*70, file=f)
            
            if results_dict.get('using_ground_truth', False):
                print(f"\n*** Using Ground Truth: {results_dict['ground_truth']} ***", file=f)
            else:
                print("\n*** No ground truth available - comparing against best found in each parameter set ***", file=f)
            
            exact_optimal_rates = results_dict['exact_optimal_rates']
            best_cuts = results_dict['best_cuts']
            
            # Shape is (time_step, zeta0, beta, alpha)
            print(f"\nExact Accuracies (% agents finding ground truth):", file=f)
            print(f"  Mean:   {exact_optimal_rates.mean():.2%}", file=f)
            print(f"  Median: {np.median(exact_optimal_rates):.2%}", file=f)
            print(f"  Min:    {exact_optimal_rates.min():.2%}", file=f)
            print(f"  Max:    {exact_optimal_rates.max():.2%}", file=f)
            
            print(f"\nTolerance-Based Success Rates:", file=f)
            for tol_pct in tolerance_percentages:
                rates = results_dict[f'rate_within_{tol_pct}pct']
                print(f"  Within {tol_pct:2d}%: Mean={rates.mean():.2%}, Min={rates.min():.2%}, Max={rates.max():.2%}", file=f)
            
            print(f"\nBest Cut Values Found:", file=f)
            print(f"  Mean:   {best_cuts.mean():.2f}", file=f)
            print(f"  Min:    {best_cuts.min():.2f}", file=f)
            print(f"  Max:    {best_cuts.max():.2f}", file=f)
            
            if 'gap_to_ground_truth' in results_dict:
                gaps = results_dict['gap_to_ground_truth']
                print(f"\nGap to Ground Truth:", file=f)
                print(f"  Mean:   {gaps.mean():.2f}", file=f)
                print(f"  Min:    {gaps.min():.2f}", file=f)
                print(f"  Max:    {gaps.max():.2f}", file=f)
                
                # Count how many parameter sets found the ground truth
                found_ground_truth = np.sum(gaps == 0)
                total_params = gaps.size
                print(f"  Parameter sets finding ground truth: {found_ground_truth}/{total_params} ({100*found_ground_truth/total_params:.1f}%)", file=f)
            
            # Best parameters for exact optimal rate — shape: (time_step, zeta0, beta, alpha)
            best_idx = np.unravel_index(np.argmax(exact_optimal_rates), exact_optimal_rates.shape)
            print(f"\nBest Parameters (Highest Exact Optimal Rate):", file=f)
            print(f"  Time Step: {time_step_range[best_idx[0]]:.4f}", file=f)
            print(f"  Zeta0:     {zeta0_range[best_idx[1]]:.4f}", file=f)
            print(f"  Beta:      {beta_range[best_idx[2]]:.4f}", file=f)
            print(f"  Alpha:     {alpha_range[best_idx[3]]:.4f}", file=f)
            print(f"  Exact Optimal Rate: {exact_optimal_rates[best_idx]:.2%}", file=f)
            print(f"  Rate within 5%: {results_dict['rate_within_5pct'][best_idx]:.2%}", file=f)
            print(f"  Best Cut: {best_cuts[best_idx]:.2f}", file=f)
            if 'gap_to_ground_truth' in results_dict:
                print(f"  Gap to Ground Truth: {results_dict['gap_to_ground_truth'][best_idx]:.2f}", file=f)
            
            print("\n" + "="*70, file=f)

    except IOError as e:
        print(f"An I/O error occurred: {e}")

    print("\n" + "="*70)
    print("AGENT-LEVEL SOLUTION QUALITY ANALYSIS")
    print("="*70)
    
    if results_dict.get('using_ground_truth', False):
        print(f"\n*** Using Ground Truth: {results_dict['ground_truth']} ***")
    else:
        print("\n*** No ground truth available - comparing against best found in each parameter set ***")
    
    exact_optimal_rates = results_dict['exact_optimal_rates']
    best_cuts = results_dict['best_cuts']
    
    # Shape is (time_step, zeta0, beta, alpha)
    print(f"\nExact Accuracies (% agents finding ground truth):")
    print(f"  Mean:   {exact_optimal_rates.mean():.2%}")
    print(f"  Median: {np.median(exact_optimal_rates):.2%}")
    print(f"  Min:    {exact_optimal_rates.min():.2%}")
    print(f"  Max:    {exact_optimal_rates.max():.2%}")
    
    print(f"\nTolerance-Based Success Rates:")
    for tol_pct in tolerance_percentages:
        rates = results_dict[f'rate_within_{tol_pct}pct']
        print(f"  Within {tol_pct:2d}%: Mean={rates.mean():.2%}, Min={rates.min():.2%}, Max={rates.max():.2%}")
    
    print(f"\nBest Cut Values Found:")
    print(f"  Mean:   {best_cuts.mean():.2f}")
    print(f"  Min:    {best_cuts.min():.2f}")
    print(f"  Max:    {best_cuts.max():.2f}")
    
    if 'gap_to_ground_truth' in results_dict:
        gaps = results_dict['gap_to_ground_truth']
        print(f"\nGap to Ground Truth:")
        print(f"  Mean:   {gaps.mean():.2f}")
        print(f"  Min:    {gaps.min():.2f}")
        print(f"  Max:    {gaps.max():.2f}")
        
        # Count how many parameter sets found the ground truth
        found_ground_truth = np.sum(gaps == 0)
        total_params = gaps.size
        print(f"  Parameter sets finding ground truth: {found_ground_truth}/{total_params} ({100*found_ground_truth/total_params:.1f}%)")
    
    # Best parameters for exact optimal rate — shape: (time_step, zeta0, beta, alpha)
    best_idx = np.unravel_index(np.argmax(exact_optimal_rates), exact_optimal_rates.shape)
    print(f"\nBest Parameters (Highest Exact Optimal Rate):")
    print(f"  Time Step: {time_step_range[best_idx[0]]:.4f}")
    print(f"  Zeta0:     {zeta0_range[best_idx[1]]:.4f}")
    print(f"  Beta:      {beta_range[best_idx[2]]:.4f}")
    print(f"  Alpha:     {alpha_range[best_idx[3]]:.4f}")
    print(f"  Exact Optimal Rate: {exact_optimal_rates[best_idx]:.2%}")
    print(f"  Rate within 5%: {results_dict['rate_within_5pct'][best_idx]:.2%}")
    print(f"  Best Cut: {best_cuts[best_idx]:.2f}")
    if 'gap_to_ground_truth' in results_dict:
        print(f"  Gap to Ground Truth: {results_dict['gap_to_ground_truth'][best_idx]:.2f}")
    
    print("\n" + "="*70)



def _slice_geometry(slice_dim, time_step_range, alpha_range, beta_range, zeta0_range):
    """
    Return geometry config for a given slice dimension.

    4D array axis mapping: 0=time_step, 1=zeta0, 2=beta, 3=alpha.

    Each slice fixes one dimension and shows a 2D heatmap in the two
    'display' axes, averaging over the one remaining 'avg' dimension.

        slice_dim='time_step'  → display: alpha(x) × beta(y),   avg over: zeta0
        slice_dim='zeta0'      → display: alpha(x) × beta(y),   avg over: time_step
        slice_dim='alpha'      → display: beta(x)  × zeta0(y),  avg over: time_step
        slice_dim='beta'       → display: alpha(x) × zeta0(y),  avg over: time_step
    """
    configs = {
        'time_step': dict(
            slice_values=time_step_range, slice_label='Δt',
            avg_label='avg over ζ₀',
            x_range=alpha_range, y_range=beta_range,
            xlabel='Alpha (α)', ylabel='Beta (β)',
            get_panel=lambda d, i: d[i].mean(axis=0),            # mean over zeta0 → (beta, alpha)
        ),
        'zeta0': dict(
            slice_values=zeta0_range, slice_label='ζ₀',
            avg_label='avg over Δt',
            x_range=alpha_range, y_range=beta_range,
            xlabel='Alpha (α)', ylabel='Beta (β)',
            get_panel=lambda d, i: d[:, i, :, :].mean(axis=0),   # mean over time_step → (beta, alpha)
        ),
        'alpha': dict(
            slice_values=alpha_range, slice_label='α',
            avg_label='avg over Δt',
            x_range=beta_range, y_range=zeta0_range,
            xlabel='Beta (β)', ylabel='Zeta0 (ζ₀)',
            get_panel=lambda d, i: d[:, :, :, i].mean(axis=0),   # mean over time_step → (zeta0, beta)
        ),
        'beta': dict(
            slice_values=beta_range, slice_label='β',
            avg_label='avg over Δt',
            x_range=alpha_range, y_range=zeta0_range,
            xlabel='Alpha (α)', ylabel='Zeta0 (ζ₀)',
            get_panel=lambda d, i: d[:, :, i, :].mean(axis=0),   # mean over time_step → (zeta0, alpha)
        ),
    }
    if slice_dim not in configs:
        raise ValueError(f"Unknown slice_dim '{slice_dim}'. Choose from: {list(configs)}")
    return configs[slice_dim]


def _sparse_labels(values, fmt='.2f', max_shown=12):
    """Return formatted tick labels, blanking alternates when too dense."""
    labels = [format(v, fmt) for v in values]
    if len(labels) <= max_shown:
        return labels
    step = len(labels) // max_shown + 1
    return [l if i % step == 0 else '' for i, l in enumerate(labels)]


def _draw_heatmap(ax, data, x_labels, y_labels, cmap, vmin, vmax, cbar_label,
                  title, xlabel, ylabel):
    sns.heatmap(
        data,
        xticklabels=x_labels,
        yticklabels=y_labels,
        cmap=cmap,
        vmin=vmin, vmax=vmax,
        cbar_kws={'label': cbar_label},
        ax=ax,
        annot=False,
        linewidths=0,
    )
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)


def create_multi_metric_sliced_heatmaps(
    results_dict,
    time_step_range,
    alpha_range,
    beta_range,
    zeta0_range,
    density,
    slice_dim='zeta0',
    tolerance_percentages=None,
    output_dir=None,
    output_file_prefix=None,
):
    """
    For a chosen `slice_dim`, produce two figures saved separately:

      Figure 1 — Core metrics  (N rows × up to 6 cols):
          exact_optimal_rates | best_cuts | mean_cuts |
          std_cuts | quality_metrics | gap_to_ground_truth*

      Figure 2 — Tolerance rates  (N rows × T cols, one per tolerance level):
          rate_within_0pct | rate_within_1pct | ... (whatever was swept)

    Each row = one slice value of `slice_dim`.
    Each cell = 2D heatmap averaged over the one remaining non-display dim.

    4D array axis mapping: 0=time_step, 1=zeta0, 2=beta, 3=alpha.
    Averaging rule per slice_dim:
        time_step → display alpha×beta,  avg over zeta0
        zeta0     → display alpha×beta,  avg over time_step
        alpha     → display beta×zeta0,  avg over time_step
        beta      → display alpha×zeta0, avg over time_step

    Parameters
    ----------
    slice_dim : str
        'time_step', 'zeta0', 'alpha', or 'beta'
    tolerance_percentages : list[int] | None
        Tolerance levels present in results_dict. If None, inferred from keys.
    output_dir : Path | str | None
        Directory to save figures. If None, figures are shown interactively.
    output_file_prefix : str | None
        Filename prefix, e.g. 'g60_10_6000'. If None a generic name is used.
    """
    cfg = _slice_geometry(slice_dim, time_step_range, alpha_range, beta_range, zeta0_range)
    slice_values = cfg['slice_values']
    n_slices = len(slice_values)
    get_panel = cfg['get_panel']
    has_gap = 'gap_to_ground_truth' in results_dict

    # -- infer tolerance keys ---------------------------------------------------
    if tolerance_percentages is None:
        tolerance_percentages = sorted(
            int(k.split('rate_within_')[1].replace('pct', ''))
            for k in results_dict if k.startswith('rate_within_')
        )
    tol_keys = [f'rate_within_{t}pct' for t in tolerance_percentages]

    # -- shared tick labels -----------------------------------------------------
    x_labels = _sparse_labels(cfg['x_range'])
    y_labels = _sparse_labels(cfg['y_range'])

    gt_suffix = f"  GT={results_dict['ground_truth']}" if has_gap else ''
    suptitle_base = (
        f'Sliced by {cfg["slice_label"]} — Density: {density}{gt_suffix}\n'
        f'({cfg["avg_label"]})'
    )

    def _save_or_show(fig, suffix):
        fig.tight_layout()
        if output_dir is not None:
            prefix = output_file_prefix or f'sliced_{slice_dim}'
            path = Path(output_dir) / f'{prefix}_{suffix}.png'
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"  Saved: {path.name}")
        else:
            plt.show()
        plt.close(fig)

    # ==========================================================================
    # Figure 1: Core metrics
    # ==========================================================================
    core_metrics = [
        ('exact_optimal_rates', 'Exact Optimal Rate',    'RdYlGn',   (0, 1)),
        ('best_cuts',           'Best Cut Found',         'viridis',  None),
        ('mean_cuts',           'Mean Cut',               'viridis',  None),
        ('std_cuts',            'Std Dev of Cuts',        'plasma',   None),
        ('quality_metrics',     'Quality (Rate × Best)', 'YlOrRd',   None),
    ]
    if has_gap:
        core_metrics.append(
            ('gap_to_ground_truth', 'Gap to Ground Truth', 'RdYlBu_r', None)
        )

    n_core = len(core_metrics)

    # Precompute panels and global vmin/vmax per metric
    core_panels = {}   # metric_key → list of 2D arrays (one per slice)
    core_ranges = {}   # metric_key → (vmin, vmax)
    for key, _, _, fixed_range in core_metrics:
        panels = [get_panel(results_dict[key], i) for i in range(n_slices)]
        core_panels[key] = panels
        if fixed_range is not None:
            core_ranges[key] = fixed_range
        else:
            stacked = np.stack(panels)
            core_ranges[key] = (stacked.min(), stacked.max())

    fig1, axes1 = plt.subplots(
        n_slices, n_core,
        figsize=(5.5 * n_core, 4.2 * n_slices),
        squeeze=False,
    )
    fig1.suptitle(f'Core Metrics — {suptitle_base}', fontsize=13, fontweight='bold', y=1.01)

    for row in range(n_slices):
        slice_val = slice_values[row]
        row_label = f'{cfg["slice_label"]} = {slice_val:.3f}'
        for col, (key, label, cmap, _) in enumerate(core_metrics):
            vmin, vmax = core_ranges[key]
            _draw_heatmap(
                axes1[row, col],
                core_panels[key][row],
                x_labels, y_labels,
                cmap, vmin, vmax,
                label,
                title=row_label if col == 0 else '',
                xlabel=cfg['xlabel'], ylabel=cfg['ylabel'] if col == 0 else '',
            )

    _save_or_show(fig1, f'sliced_by_{slice_dim}_core')

    # ==========================================================================
    # Figure 2: Tolerance rates
    # ==========================================================================
    if not tol_keys:
        return

    tol_panels = {}   # key → list of 2D arrays
    for key in tol_keys:
        if key in results_dict:
            tol_panels[key] = [get_panel(results_dict[key], i) for i in range(n_slices)]

    n_tol = len(tol_panels)
    if n_tol == 0:
        return

    fig2, axes2 = plt.subplots(
        n_slices, n_tol,
        figsize=(5.5 * n_tol, 4.2 * n_slices),
        squeeze=False,
    )
    fig2.suptitle(f'Tolerance Rates — {suptitle_base}', fontsize=13, fontweight='bold', y=1.01)

    tol_items = [(k, tol_panels[k]) for k in tol_keys if k in tol_panels]

    for row in range(n_slices):
        slice_val = slice_values[row]
        row_label = f'{cfg["slice_label"]} = {slice_val:.3f}'
        for col, (key, panels) in enumerate(tol_items):
            pct = key.replace('rate_within_', '').replace('pct', '')
            _draw_heatmap(
                axes2[row, col],
                panels[row],
                x_labels, y_labels,
                'RdYlGn', 0, 1,
                f'Rate within {pct}%',
                title=row_label if col == 0 else '',
                xlabel=cfg['xlabel'], ylabel=cfg['ylabel'] if col == 0 else '',
            )

    _save_or_show(fig2, f'sliced_by_{slice_dim}_tolerance')


def param_sweep_directory(
    dir_path, 
    output_dir='agent_sweep_results',
    tolerance_percentages=[0, 1, 2, 5, 10],
    agents=256,
    max_steps=50,
    device='cpu',
    ground_truth_file='Dataset_Summary.txt',
    type='MAXCUT',
    dtype=torch.float32
):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    OUTPUT_DIR = f'./{output_dir}'
    
    # Load ground truth data
    ground_truth_dict = load_ground_truth_from_summary(ground_truth_file)
    
    # Original
#     time_step_values = np.linspace(0.7, 0.7, 1)
#     alpha_values = np.linspace(0.1, 0.5, 20)
#     beta_values = np.linspace(0.1, 0.5, 20)
#     zeta0_values = np.linspace(0.06, 0.06, 1)

    # Copied from 1000 node (for sweeping all node sizes, took too long for 4.5k and 5k)
#     time_step_values = np.linspace(0.05, 0.8, 16)
#     alpha_values = np.linspace(0.35, 0.35, 1)
#     beta_values = np.linspace(0.289, 0.289, 1)
#     zeta0_values = np.linspace(0.06, 0.06, 1)
 
    time_step_values = np.linspace(0.1, 0.1, 1)
    alpha_values = np.linspace(0.35, 0.35, 1)
    beta_values = np.linspace(0.289, 0.289, 1)
    zeta0_values = np.linspace(0.06, 0.06, 1)
 
    
    print(f"Processing directory: {dir_path}")
    print(f"Device: {device}")
    print(f"Agents per experiment: {agents}")
    print(f"Tolerance levels: {tolerance_percentages}%")
    print(f"Ground truth loaded for {len(ground_truth_dict)} datasets")
    print()
    
    for in_file in input_files:
        fully_qualified = os.path.join(dir_path, in_file)
        stem = Path(fully_qualified).stem
        
        parts = stem.split("_")
        if len(parts) >= 2:
            num_nodes = parts[0]
            density = parts[1]
            seed = parts[2]
        else:
            num_nodes = "unknown"
            density = "unknown"
            seed = None
        
        print(f"\n{'='*70}")
        print(f"Processing: {in_file}")
        print(f"{'='*70}")
        
        results_dict = parameter_sweep_4d_agent_analysis(
            input_file=fully_qualified,
            time_step_range=time_step_values,
            alpha_range=alpha_values,
            beta_range=beta_values,
            zeta0_range=zeta0_values,
            device=device,
            max_steps=max_steps,
            agents=agents,
            tolerance_percentages=tolerance_percentages,
            output_dir=OUTPUT_DIR,
            density=density,
            num_nodes=num_nodes,
            seed=seed,
            ground_truth_dict=ground_truth_dict,
            type=type,
            dtype=dtype
        )
        
        output_path = Path(OUTPUT_DIR)

#         with open(output_path / f'results_dict.json', 'w') as json_file:
#             json.dump(results_dict, json_file, indent=4)

        print_agent_analysis(results_dict, time_step_values, alpha_values, beta_values, zeta0_values, tolerance_percentages, file_out=output_path / f'{in_file}_param_analysis.txt')
         
#         create_comparison_heatmaps(
#             results_dict, time_step_values, alpha_values, beta_values, zeta0_values, density,
#             output_file=output_path / f'comparison_{density}_{num_nodes}.png'
#         )
#         create_tolerance_comparison_heatmaps(
#             results_dict, time_step_values, alpha_values, beta_values, zeta0_values,
#             tolerance_percentages, density,
#             output_file=output_path / f'tolerance_comparison_{density}_{num_nodes}.png'
#         )
#         # Slice by each of the 4 dimensions — produces 2 files per slice_dim:
#         #   *_core.png (6 core metrics) and *_tolerance.png (per-tolerance rates)
#         for slice_dim in ['time_step', 'zeta0', 'alpha', 'beta']:
#             create_multi_metric_sliced_heatmaps(
#                 results_dict, time_step_values, alpha_values, beta_values, zeta0_values, density,
#                 slice_dim=slice_dim,
#                 tolerance_percentages=tolerance_percentages,
#                 output_dir=output_path,
#                 output_file_prefix=f'{stem}_{density}_{num_nodes}',
#             )
         
        print(f"\nAll results for {in_file} saved to: {OUTPUT_DIR}")


def find_num_iterations_directory(
    dir_path, 
    output_dir='agent_sweep_results',
    tolerance_percentages=[0, 1, 2, 5, 10],
    agents=512,
    max_steps=1024,
    device='cuda',
    ground_truth_file='Dataset_Summary.txt',
    time_step = 0.1,
    type='MAXCUT',
    dtype=torch.float32
):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    OUTPUT_DIR = f'./{output_dir}'
    
    # Load ground truth data
    ground_truth_dict = load_ground_truth_from_summary(ground_truth_file)
    
    # time_step_values = np.linspace(0.1, 0.7, 7)
    # alpha_values = np.linspace(0.1, 0.6, 25)
    # beta_values = np.linspace(0.1, 0.6, 25)
    # zeta0_values = np.linspace(0.06, 0.06, 1)

    # time_step_values = np.linspace(0.5, 0.5, 1)
    # alpha_values = np.linspace(0.3, 0.3, 1)
    # beta_values = np.linspace(0.3, 1, 8)
    # zeta0_values = np.linspace(0.06, 0.06, 1)

    # 1000 node
    time_step_values = np.linspace(time_step, time_step, 1)
    alpha_values = np.linspace(0.35, 0.35, 1)
    beta_values = np.linspace(0.289, 0.289, 1)
    zeta0_values = np.linspace(0.06, 0.06, 1)
    
    print(f"Processing directory: {dir_path}")
    print(f"Device: {device}")
    print(f"Agents per experiment: {agents}")
    print(f"Tolerance levels: {tolerance_percentages}%")
    print(f"Ground truth loaded for {len(ground_truth_dict)} datasets")
    print()

    output_path = Path(OUTPUT_DIR)

    convergence_result = []
    
    for in_file in input_files:
        fully_qualified = os.path.join(dir_path, in_file)
        stem = Path(fully_qualified).stem
        
        parts = stem.split("_")
        if len(parts) >= 3:
            num_nodes = parts[0]
            density = parts[1]
            seed = parts[2]
        else:
            num_nodes = "unknown"
            density = "unknown"
            seed = "unknown"
        
        print(f"\n{'='*70}")
        print(f"Processing: {in_file}")
        print(f"{'='*70}")

        # 1. Run the parameter sweep
        # 2. Extract out the within 5% tolerance rate graphs for convergence checking. Threshold = 5% with minimum 98%
        # 3. Double the number of max_steps until hit the threshold. Then binary search backwards

        # keep track of iteration count and the current threshold
        num_iterations = 2
        rate = 0.0

        failed = False

        while rate < 0.98:
            num_iterations *= 2
            results_dict = parameter_sweep_4d_agent_analysis(
                input_file=fully_qualified,
                time_step_range=time_step_values,
                alpha_range=alpha_values,
                beta_range=beta_values,
                zeta0_range=zeta0_values,
                device=device,
                max_steps=num_iterations,
                agents=agents,
                tolerance_percentages=tolerance_percentages,
                output_dir=OUTPUT_DIR,
                density=density,
                num_nodes=num_nodes,
                seed=seed,
                ground_truth_dict=ground_truth_dict,
                type=type,
                dtype=dtype
            )
            rates = results_dict['rate_within_2pct']
            rate = rates.max()
            print(f'Current iterations = {num_iterations}, Current rate: {rate}')

            if num_iterations >= max_steps:
                iteration_dict = {'Name' : in_file, 'Iterations': -1}
                convergence_result.append(iteration_dict)
                failed = True
                print(f"Status of failed: {failed}")
                print("Did not converge for this test")
                break

        if not failed:

            print(f"Status of failed: {failed}")
        
            lower_bound = num_iterations // 2
            upper_bound = num_iterations
            
            while upper_bound - lower_bound > 1:
                mid = (lower_bound + upper_bound) // 2
                print(f"Testing mid: {mid}")

                results_dict = parameter_sweep_4d_agent_analysis(
                    input_file=fully_qualified,
                    time_step_range=time_step_values,
                    alpha_range=alpha_values,
                    beta_range=beta_values,
                    zeta0_range=zeta0_values,
                    device=device,
                    max_steps=mid,
                    agents=agents,
                    tolerance_percentages=tolerance_percentages,
                    output_dir=OUTPUT_DIR,
                    density=density,
                    num_nodes=num_nodes,
                    ground_truth_dict=ground_truth_dict,
                    type=type,
                    dtype=dtype
                )

                rates = results_dict['rate_within_2pct']
                rate = rates.max()
                print(f'Testing mid = {mid}, Current rate: {rate}')

                if rate > 0.98:
                    upper_bound = mid  # Converged, try smaller
                else:
                    lower_bound = mid  # Not converged, try larger

            # Save the upper bound as the number of iterations
            num_iterations = upper_bound

            iteration_dict = {'Name' : in_file, 'Iterations': num_iterations}
            convergence_result.append(iteration_dict)
            
            print(f'File = {in_file}, Final Iterations: {num_iterations}')

            print_agent_analysis(results_dict, time_step_values, alpha_values, beta_values, zeta0_values, tolerance_percentages, file_out=output_path / f'{in_file}_param_analysis.txt')
             
            print(f"\nAll results for {in_file} saved to: {OUTPUT_DIR}")


    # 2. Convert list of dicts to a DataFrame
    df = pd.DataFrame(convergence_result)
    
    # 3. Ensure columns are in the correct order
    column_order = ['Name', 'Iterations']
    df = df[column_order]
    
    # 4. Save to CSV (index=False prevents an extra column of numbers)
    df.to_csv(output_path / f"convergence_result.csv", index=False)
    
    print("CSV generated successfully!")

    clean_text = tabulate.tabulate(convergence_result, headers="keys", tablefmt="plain")

    with open(output_path / f"convergence_result.txt", "w") as f:
        f.write(clean_text)


def step_num_iterations_directory(
    dir_path, 
    output_dir='agent_sweep_results',
    tolerance_percentages=[0, 1, 2, 5, 10],
    agents=512,
    max_steps=50,
    device='cpu',
    ground_truth_file='Dataset_Summary.txt'
):
    input_files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
    OUTPUT_DIR = f'./{output_dir}'
    
    # Load ground truth data
    ground_truth_dict = load_ground_truth_from_summary(ground_truth_file)
    
    time_step_values = np.linspace(0.4, 0.4, 1)
    alpha_values = np.linspace(0.35, 0.35, 1)
    beta_values = np.linspace(0.289, 0.289, 1)
    zeta0_values = np.linspace(0.06, 0.06, 1)
    
    print(f"Processing directory: {dir_path}")
    print(f"Device: {device}")
    print(f"Agents per experiment: {agents}")
    print(f"Tolerance levels: {tolerance_percentages}%")
    print(f"Ground truth loaded for {len(ground_truth_dict)} datasets")
    print()

    output_path = Path(OUTPUT_DIR)

    
    for in_file in input_files:

        convergence_result = []
        fully_qualified = os.path.join(dir_path, in_file)
        stem = Path(fully_qualified).stem
        
        parts = stem.split("_")
        if len(parts) >= 2:
            num_nodes = parts[0]
            density = parts[1]
        else:
            num_nodes = "unknown"
            density = "unknown"
        
        print(f"\n{'='*70}")
        print(f"Processing: {in_file}")
        print(f"{'='*70}")

        # 1. Run the parameter sweep
        # 2. Extract out the within 5% tolerance rate graphs for convergence checking. Threshold = 5% with minimum 98%
        # 3. Double the number of max_steps until hit the threshold. Then binary search backwards

        # keep track of iteration count and the current threshold
        num_iterations = 1
        rate = 0.0

        failed = False

        while num_iterations < max_steps:
            results_dict = parameter_sweep_4d_agent_analysis(
                input_file=fully_qualified,
                time_step_range=time_step_values,
                alpha_range=alpha_values,
                beta_range=beta_values,
                zeta0_range=zeta0_values,
                device=device,
                max_steps=num_iterations,
                agents=agents,
                tolerance_percentages=tolerance_percentages,
                output_dir=OUTPUT_DIR,
                density=density,
                num_nodes=num_nodes,
                ground_truth_dict=ground_truth_dict
            )
            rates = results_dict['rate_within_2pct']
            rate = rates.max()
            print(f'Current iterations = {num_iterations}, Current rate: {rate}')

            # Save the upper bound as the number of iterations

            iteration_dict = {'Iteration' : num_iterations, 'Rate': rate}
            convergence_result.append(iteration_dict)
            
            print(f'File = {in_file}, Final Rate: {rate}')

            print_agent_analysis(results_dict, time_step_values, alpha_values, beta_values, zeta0_values, tolerance_percentages, file_out=output_path / f'{in_file}_param_analysis.txt')
            num_iterations += 1
             

        # 2. Convert list of dicts to a DataFrame
        df = pd.DataFrame(convergence_result)
        
        # 3. Ensure columns are in the correct order
        column_order = ['Iteration', 'Rate']
        df = df[column_order]
        
        # 4. Save to CSV (index=False prevents an extra column of numbers)
        df.to_csv(output_path / f"{in_file}_iteration_step.csv", index=False)
        
        print("CSV generated successfully!")

        clean_text = tabulate.tabulate(convergence_result, headers="keys", tablefmt="plain")

        with open(output_path / f"{in_file}_iteration_step.txt", "w") as f:
            f.write(clean_text)



if __name__ == "__main__":
    # param_sweep_directory(
    #     "MAXCUT_datasets/60-node_binary/any_density", 
    #     output_dir="against_gt_4d/agent_sweep_results",
    #     ground_truth_file="MAXCUT_datasets/Dataset_Summary.txt"
    # )
#     param_sweep_directory(
#         "MAXCUT_datasets/Iteration_Scaling", 
#         output_dir="against_gt_4d/agent_sweep_results_nodes",
#         ground_truth_file="MAXCUT_datasets/Dataset_Summary.txt"
#     )
#     param_sweep_directory(
#         "MAXCUT_datasets/Single_60", 
#         "MAXCUT_datasets/Single_60", 
# #        output_dir="sweep_out/fixed_time_256agents",
# #        output_dir="sweep_out/fixed_time_beta_256agents",
# #        output_dir="sweep_out/delete_no_noise_32agents",
# #        output_dir="sweep_out/fixed_time_beta_1024agents",
# #        output_dir="sweep_out/fixed_time_beta_noise_1024agents",
# #        output_dir="sweep_out/fixed_time_beta_noise_1024agents",
# #        output_dir="sweep_out/fixed_time_beta_noise_1024agents_densities",
# #        output_dir="sweep_out/all_fixed_densities",
# #        output_dir="sweep_out/all_fixed_n_node_binary",
#         output_dir="sweep_out/heatmap_60",
# 
#         ground_truth_file="MAXCUT_datasets/Dataset_Summary.txt"
# #        ground_truth_file="standard_ground_truths.txt"
#     )

    size_groups = ['g100', 'g500', 'g1000', 'g1500', 'g2000', 'g2500', 'g3000', 'g3500', 'g4000', 'g4500', 'g5000']

    # Used for float 64
    # time_steps = [0.9, 0.55, 0.5, 0.45, 0.35, 0.35, 0.3, 0.3, 0.25, 0.15, 0.1]

    # Testing for float 16
    time_steps = [0.8, 0.45, 0.4, 0.35, 0.25, 0.25, 0.2, 0.2, 0.15, 0.1, 0.05]


#     size_groups = ['g4500', 'g5000']
#     time_steps = [0.15, 0.1] 

#    size_groups = ['g4500', 'g5000']

#     size = size_groups[4]
# 
#     param_sweep_directory (
#         f"MAXCUT_datasets/Course_Grain/{size}", 
#         output_dir=f"sweep_out/qubo_{size}",
#         ground_truth_file="course_grain_ground_truths.txt",
#         type='QUBO'
#     )



#    print(load_ground_truth_from_summary(summary_file="course_grain_ground_truths.txt"))

    for i in range(len(size_groups)):

        size = size_groups[i]
        time = time_steps[i]

#        param_sweep_directory (
#            f"MAXCUT_datasets/Course_Grain/{size}", 
#            output_dir=f"sweep_out/sweep_{size}",
#            ground_truth_file="course_grain_ground_truths.txt"
#        )
#

        find_num_iterations_directory (
            f"MAXCUT_datasets/Course_Grain/{size}", 
            output_dir=f"sweep_out/fp16_maxcut_num_iter_{size}",
            ground_truth_file="course_grain_ground_truths.txt",
            time_step = time,
            agents=32,
            type='MAXCUT',
            dtype=torch.float16
        )

        find_num_iterations_directory (
            f"MAXCUT_datasets/Course_Grain/{size}", 
            output_dir=f"sweep_out/fp16_qubo_num_iter_{size}",
            ground_truth_file="course_grain_ground_truths.txt",
            time_step = time,
            agents=32,
            type='QUBO',
            dtype=torch.float16
        )


#         find_num_iterations_directory (
#             f"MAXCUT_datasets/Course_Grain/{size}", 
#             output_dir=f"sweep_out/fp64_maxcut_num_iter_{size}",
#             ground_truth_file="course_grain_ground_truths.txt",
#             time_step = time,
#             agents=32,
#             type='MAXCUT',
#             dtype=torch.float64
#         )
# 
# 
#         find_num_iterations_directory (
#             f"MAXCUT_datasets/Course_Grain/{size}", 
#             output_dir=f"sweep_out/fp64_qubo_num_iter_{size}",
#             ground_truth_file="course_grain_ground_truths.txt",
#             time_step = time,
#             agents=32,
#             type='QUBO',
#             dtype=torch.float64
#         )



#     find_num_iterations_directory (
#         "MAXCUT_datasets/1000-node", 
#         output_dir="sweep_out/1000-node",
#         ground_truth_file="course_grain_ground_truths.txt"
# 	)

#     step_num_iterations_directory(
#         "MAXCUT_datasets/Single_60", 
#         output_dir="sweep_out/Iteration_step",
#         ground_truth_file="MAXCUT_datasets/Dataset_Summary.txt"
# 	)




#    load_ground_truth_from_summary("standard_ground_truths.txt")

    # param_sweep_directory(
    #     "MAXCUT_datasets/Iteration_Scaling", 
    #     output_dir="against_gt_4d/agent_sweep_results_nodes",
    #     ground_truth_file="MAXCUT_datasets/Dataset_Summary.txt"
    # )

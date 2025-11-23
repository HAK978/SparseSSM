"""
Analyze column-specific (state dimension) pruning patterns.
Identify which SSM state dimensions are consistently heavily pruned across layers.

Usage:
    python column_pattern_analysis.py <overlap_dir>

Example:
    python column_pattern_analysis.py experiments/m370m_ssm50_mask/2025-10-14_01-09-26/overlap
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import pandas as pd
import argparse


def analyze_column_patterns(overlap_dir):
    """
    Analyze pruning patterns per column (SSM state dimension).
    """
    layer_dirs = sorted(glob.glob(os.path.join(overlap_dir, "layer*")))
    layer_dirs = [d for d in layer_dirs if os.path.isdir(d) and 'layer' in os.path.basename(d)]
    
    if not layer_dirs:
        print(f"❌ No layer directories found in {overlap_dir}")
        return
    
    print(f"\n{'='*70}")
    print("COLUMN-SPECIFIC PRUNING PATTERN ANALYSIS")
    print(f"{'='*70}\n")
    print(f"Analyzing {len(layer_dirs)} layers...\n")
    
    # Store column sparsity for each layer
    all_column_sparsity = []  # Shape: (num_layers, 16)
    layer_names = []
    
    for layer_dir in layer_dirs:
        layer_name = os.path.basename(layer_dir)
        mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
        
        if not os.path.exists(mask_path):
            print(f"⚠️  Skipping {layer_name} - no mask file")
            continue
        
        mask = torch.load(mask_path, weights_only=True)
        pruned = (~mask).cpu().numpy().astype(float)
        
        # Calculate sparsity per column
        col_sparsity = pruned.mean(axis=0) * 100  # Percentage pruned per column
        
        all_column_sparsity.append(col_sparsity)
        layer_names.append(layer_name)
        print(f"  Processed {layer_name}")
    
    # Convert to array
    column_matrix = np.array(all_column_sparsity)  # Shape: (48, 16)
    
    print(f"\n✅ Collected data from {len(layer_names)} layers\n")
    
    # Analysis 1: Which columns are consistently heavily pruned?
    print(f"{'='*70}")
    print("COLUMN STATISTICS ACROSS ALL LAYERS")
    print(f"{'='*70}\n")
    
    column_stats = pd.DataFrame({
        'Column': range(16),
        'Mean_Sparsity': column_matrix.mean(axis=0),
        'Std_Sparsity': column_matrix.std(axis=0),
        'Min_Sparsity': column_matrix.min(axis=0),
        'Max_Sparsity': column_matrix.max(axis=0),
        'Layers_High_Sparsity': (column_matrix > 60).sum(axis=0),  # >60% pruned
    })
    
    column_stats = column_stats.sort_values('Mean_Sparsity', ascending=False)
    
    print(column_stats.to_string(index=False))
    print()
    
    # Analysis 2: Identify "heavy" vs "light" columns
    heavy_threshold = 55  # Average >55% pruned = heavy
    light_threshold = 45  # Average <45% pruned = light
    
    heavy_columns = column_stats[column_stats['Mean_Sparsity'] > heavy_threshold]['Column'].tolist()
    light_columns = column_stats[column_stats['Mean_Sparsity'] < light_threshold]['Column'].tolist()
    moderate_columns = column_stats[
        (column_stats['Mean_Sparsity'] >= light_threshold) & 
        (column_stats['Mean_Sparsity'] <= heavy_threshold)
    ]['Column'].tolist()
    
    print(f"{'='*70}")
    print("COLUMN CATEGORIZATION")
    print(f"{'='*70}\n")
    print(f"Heavily Pruned Columns (avg >55%): {heavy_columns}")
    print(f"Lightly Pruned Columns (avg <45%): {light_columns}")
    print(f"Moderate Columns: {moderate_columns}\n")
    
    # Analysis 3: Check consistency across layers
    print(f"{'='*70}")
    print("CONSISTENCY ANALYSIS")
    print(f"{'='*70}\n")
    
    # For each column, count how many layers have it as "heavy" (>60%)
    for col in range(16):
        heavy_count = (column_matrix[:, col] > 60).sum()
        light_count = (column_matrix[:, col] < 40).sum()
        print(f"Column {col:2d}: Heavy in {heavy_count:2d}/48 layers, Light in {light_count:2d}/48 layers")
    
    print()
    
    # Analysis 4: Find common patterns
    print(f"{'='*70}")
    print("COMMON PRUNING PATTERNS")
    print(f"{'='*70}\n")
    
    # For each layer, identify which columns are heavily pruned
    pattern_frequency = {}
    
    for i, layer_name in enumerate(layer_names):
        heavy_cols = [j for j in range(16) if column_matrix[i, j] > 60]
        pattern = tuple(heavy_cols)
        
        if len(heavy_cols) > 0:
            if pattern not in pattern_frequency:
                pattern_frequency[pattern] = []
            pattern_frequency[pattern].append(layer_name)
    
    # Show most common patterns
    sorted_patterns = sorted(pattern_frequency.items(), key=lambda x: len(x[1]), reverse=True)
    
    print("Most common patterns of heavily pruned columns (>60%):\n")
    for i, (pattern, layers) in enumerate(sorted_patterns[:10]):
        if i >= 5:  # Show top 5
            break
        print(f"{i+1}. Columns {list(pattern)}")
        print(f"   Occurs in {len(layers)} layers: {', '.join(layers[:5])}{' ...' if len(layers) > 5 else ''}")
        print()
    
    # Visualization
    output_dir = os.path.join(os.path.dirname(overlap_dir), "column_analysis")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"{'='*70}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*70}\n")
    
    # Plot 1: Heatmap of column sparsity across layers
    plt.figure(figsize=(12, 10))
    sns.heatmap(column_matrix, 
                xticklabels=[f'Col{i}' for i in range(16)],
                yticklabels=layer_names,
                cmap='RdYlGn_r',
                vmin=0, vmax=100,
                cbar_kws={'label': 'Sparsity (%)'},
                annot=False)
    plt.title('Column Sparsity Across All Layers', fontsize=14, fontweight='bold')
    plt.xlabel('SSM State Dimension (Column)', fontsize=12)
    plt.ylabel('Layer', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'column_sparsity_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: column_sparsity_heatmap.png")
    
    # Plot 2: Average sparsity per column
    plt.figure(figsize=(12, 6))
    colors = ['red' if s > heavy_threshold else 'blue' if s < light_threshold else 'gray' 
              for s in column_stats.sort_values('Column')['Mean_Sparsity']]
    plt.bar(range(16), column_stats.sort_values('Column')['Mean_Sparsity'], color=colors, edgecolor='black')
    plt.axhline(50, color='black', linestyle='--', linewidth=2, label='50% (overall target)')
    plt.axhline(heavy_threshold, color='red', linestyle=':', alpha=0.7, label=f'Heavy threshold ({heavy_threshold}%)')
    plt.axhline(light_threshold, color='blue', linestyle=':', alpha=0.7, label=f'Light threshold ({light_threshold}%)')
    plt.xlabel('SSM State Dimension (Column)', fontsize=12)
    plt.ylabel('Average Sparsity (%)', fontsize=12)
    plt.title('Average Column Sparsity Across All Layers', fontsize=14, fontweight='bold')
    plt.xticks(range(16), [f'Col{i}' for i in range(16)])
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'average_column_sparsity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: average_column_sparsity.png")
    
    # Plot 3: Standard deviation per column
    plt.figure(figsize=(12, 6))
    plt.bar(range(16), column_stats.sort_values('Column')['Std_Sparsity'], 
            color='purple', alpha=0.7, edgecolor='black')
    plt.xlabel('SSM State Dimension (Column)', fontsize=12)
    plt.ylabel('Std Dev of Sparsity (%)', fontsize=12)
    plt.title('Consistency of Column Sparsity Across Layers', fontsize=14, fontweight='bold')
    plt.xticks(range(16), [f'Col{i}' for i in range(16)])
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'column_sparsity_std.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: column_sparsity_std.png")
    
    # Plot 4: Column sparsity distribution over layers
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for col in range(16):
        ax = axes[col]
        ax.hist(column_matrix[:, col], bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(50, color='red', linestyle='--', linewidth=1.5)
        ax.set_title(f'Column {col}', fontweight='bold')
        ax.set_xlabel('Sparsity (%)')
        ax.set_ylabel('# Layers')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Distribution of Column Sparsity Across Layers', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'column_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: column_distributions.png")
    
    # Save summary CSV
    summary_path = os.path.join(output_dir, 'column_summary.csv')
    column_stats.to_csv(summary_path, index=False)
    print(f"  💾 Saved: column_summary.csv")
    
    # Save detailed matrix
    detailed_df = pd.DataFrame(column_matrix, 
                              columns=[f'Col{i}' for i in range(16)],
                              index=layer_names)
    detailed_path = os.path.join(output_dir, 'column_sparsity_by_layer.csv')
    detailed_df.to_csv(detailed_path)
    print(f"  💾 Saved: column_sparsity_by_layer.csv")
    
    print(f"\n{'='*70}")
    print(f"✅ Analysis complete! Results saved to {output_dir}")
    print(f"{'='*70}\n")
    
    return column_matrix, column_stats, heavy_columns, light_columns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze column-specific pruning patterns in SSM layers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python column_pattern_analysis.py experiments/m370m_ssm50_mask/.../overlap
        """
    )
    
    parser.add_argument(
        "overlap_dir",
        type=str,
        help="Path to the overlap directory containing layer subdirectories"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.overlap_dir):
        print(f"❌ Error: Directory not found: {args.overlap_dir}")
        exit(1)
    
    analyze_column_patterns(args.overlap_dir)
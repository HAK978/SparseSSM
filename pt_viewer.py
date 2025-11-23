"""
View and analyze mask patterns from .pt files
Shows which specific rows are pruned/kept and looks for patterns
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import json

def analyze_layer_mask(layer_path, layer_idx):
    """Analyze mask for a single layer"""
    
    # Load the mask
    mask_path = os.path.join(layer_path, "mask_final_bool.pt")
    if not os.path.exists(mask_path):
        print(f"❌ Mask not found: {mask_path}")
        return None
    
    mask = torch.load(mask_path)  # Shape: (D, N) - e.g., (2048, 16)
    print(f"\n{'='*70}")
    print(f"Layer {layer_idx} Mask Analysis")
    print(f"{'='*70}")
    print(f"Mask shape: {mask.shape} (rows={mask.shape[0]}, cols={mask.shape[1]})")
    print(f"Total parameters: {mask.numel()}")
    print(f"Parameters kept: {mask.sum().item()} ({mask.float().mean().item()*100:.2f}%)")
    print(f"Parameters pruned: {(~mask).sum().item()} ({(~mask).float().mean().item()*100:.2f}%)")
    
    # Analyze row-wise patterns
    row_sums = mask.sum(dim=1)  # How many params kept per row (0 to 16)
    fully_pruned_rows = (row_sums == 0).nonzero().squeeze()
    fully_kept_rows = (row_sums == mask.shape[1]).nonzero().squeeze()
    mixed_rows = ((row_sums > 0) & (row_sums < mask.shape[1])).nonzero().squeeze()
    
    print(f"\n📊 Row Statistics:")
    print(f"   Fully pruned rows: {len(fully_pruned_rows)} (all {mask.shape[1]} params pruned)")
    print(f"   Fully kept rows: {len(fully_kept_rows)} (all {mask.shape[1]} params kept)")
    print(f"   Mixed rows: {len(mixed_rows)} (some pruned, some kept)")
    print(f"   Structured: {len(fully_pruned_rows) + len(fully_kept_rows)} / {mask.shape[0]} = {(len(fully_pruned_rows) + len(fully_kept_rows)) / mask.shape[0] * 100:.1f}%")
    
    # Show which specific rows
    if len(fully_pruned_rows) > 0:
        print(f"\n🔍 Fully Pruned Row Indices (first 20):")
        indices = fully_pruned_rows.tolist() if fully_pruned_rows.dim() > 0 else [fully_pruned_rows.item()]
        print(f"   {indices[:20]}")
        if len(indices) > 20:
            print(f"   ... and {len(indices) - 20} more")
        
        # Check for patterns
        indices_arr = np.array(indices)
        if len(indices) > 1:
            diffs = np.diff(indices_arr)
            is_contiguous = np.all(diffs == 1)
            is_regular = len(np.unique(diffs)) == 1
            
            print(f"\n   Pattern Analysis:")
            print(f"   - Contiguous? {is_contiguous} (e.g., 0,1,2,3...)")
            print(f"   - Regular spacing? {is_regular}")
            if is_regular and not is_contiguous:
                print(f"     Spacing: every {diffs[0]} rows")
    
    if len(fully_kept_rows) > 0:
        print(f"\n✅ Fully Kept Row Indices (first 20):")
        indices = fully_kept_rows.tolist() if fully_kept_rows.dim() > 0 else [fully_kept_rows.item()]
        print(f"   {indices[:20]}")
        if len(indices) > 20:
            print(f"   ... and {len(indices) - 20} more")
    
    # Analyze column-wise patterns
    col_sums = mask.sum(dim=0)
    print(f"\n📊 Column Statistics:")
    print(f"   Params kept per column: min={col_sums.min().item()}, max={col_sums.max().item()}, mean={col_sums.float().mean().item():.1f}")
    print(f"   Columns: {col_sums.tolist()}")
    
    # Show distribution of row densities
    row_densities = row_sums.float() / mask.shape[1]
    print(f"\n📊 Row Density Distribution:")
    print(f"   Min: {row_densities.min().item():.3f} (0.0 = fully pruned)")
    print(f"   Max: {row_densities.max().item():.3f} (1.0 = fully kept)")
    print(f"   Mean: {row_densities.mean().item():.3f}")
    print(f"   Std: {row_densities.std().item():.3f}")
    
    # Histogram of row densities
    bins = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    hist, _ = np.histogram(row_densities.numpy(), bins=bins)
    print(f"\n   Density Bins:")
    for i in range(len(bins)-1):
        pct = (hist[i] / mask.shape[0]) * 100
        print(f"   {bins[i]:.2f}-{bins[i+1]:.2f}: {hist[i]:4d} rows ({pct:5.1f}%)")
    
    return {
        'mask': mask,
        'fully_pruned_rows': fully_pruned_rows,
        'fully_kept_rows': fully_kept_rows,
        'mixed_rows': mixed_rows,
        'row_densities': row_densities
    }


def visualize_mask(mask, layer_idx, output_path):
    """Create visualizations of the mask"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Layer {layer_idx} Mask Visualization', fontsize=16, fontweight='bold')
    
    # 1. Full mask heatmap
    ax = axes[0, 0]
    im = ax.imshow(mask.float().numpy(), cmap='RdYlGn', aspect='auto', interpolation='nearest')
    ax.set_title('Full Mask (Green=Keep, Red=Prune)', fontweight='bold')
    ax.set_xlabel('Column (N dimension)')
    ax.set_ylabel('Row (D dimension)')
    plt.colorbar(im, ax=ax)
    
    # 2. Row density (how sparse is each row?)
    ax = axes[0, 1]
    row_density = mask.float().mean(dim=1).numpy()
    ax.plot(row_density, linewidth=0.5, alpha=0.7)
    ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='50% density')
    ax.axhline(0.0, color='red', linestyle='-', alpha=0.3, label='Fully pruned')
    ax.axhline(1.0, color='green', linestyle='-', alpha=0.3, label='Fully kept')
    ax.set_title('Row Density (Per-Row Sparsity)', fontweight='bold')
    ax.set_xlabel('Row Index')
    ax.set_ylabel('Density (fraction kept)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Row density histogram
    ax = axes[1, 0]
    ax.hist(row_density, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Target sparsity')
    ax.set_title('Row Density Distribution', fontweight='bold')
    ax.set_xlabel('Density (fraction kept)')
    ax.set_ylabel('Number of Rows')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 4. Column density
    ax = axes[1, 1]
    col_density = mask.float().mean(dim=0).numpy()
    ax.bar(range(len(col_density)), col_density, edgecolor='black', alpha=0.7)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=2, label='Target sparsity')
    ax.set_title('Column Density', fontweight='bold')
    ax.set_xlabel('Column Index')
    ax.set_ylabel('Density (fraction kept)')
    ax.set_ylim([0, 1])
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved visualization: {output_path}")


def compare_layers(exp_dir, layers_to_compare=[0, 1, 10, 31, 34, 47]):
    """Compare masks across multiple layers"""
    
    print(f"\n{'='*70}")
    print(f"Comparing Layers: {layers_to_compare}")
    print(f"{'='*70}")
    
    results = []
    for layer_idx in layers_to_compare:
        layer_path = os.path.join(exp_dir, "overlap", f"layer{layer_idx:02d}")
        result = analyze_layer_mask(layer_path, layer_idx)
        if result:
            results.append((layer_idx, result))
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 1. Structured sparsity comparison
    ax = axes[0]
    layers = [r[0] for r in results]
    structured_counts = [(len(r[1]['fully_pruned_rows']) + len(r[1]['fully_kept_rows'])) for r in results]
    total_rows = results[0][1]['mask'].shape[0]
    structured_pcts = [c / total_rows * 100 for c in structured_counts]
    
    bars = ax.bar(range(len(layers)), structured_pcts, alpha=0.7, edgecolor='black')
    # Color layers 31 and 34 differently
    for i, layer_idx in enumerate(layers):
        if layer_idx in [31, 34]:
            bars[i].set_color('red')
            bars[i].set_alpha(1.0)
    
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f'L{l}' for l in layers])
    ax.set_ylabel('Structured Sparsity (%)', fontweight='bold', fontsize=12)
    ax.set_title('Structured Sparsity Comparison', fontweight='bold', fontsize=14)
    ax.axhline(50, color='orange', linestyle='--', alpha=0.5, label='50% threshold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Add value labels on bars
    for i, (v, layer_idx) in enumerate(zip(structured_pcts, layers)):
        ax.text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)
    
    # 2. Row density distributions
    ax = axes[1]
    for layer_idx, result in results:
        row_densities = result['row_densities'].numpy()
        color = 'red' if layer_idx in [31, 34] else None
        linewidth = 3 if layer_idx in [31, 34] else 1
        ax.hist(row_densities, bins=30, alpha=0.5, label=f'Layer {layer_idx}',
                edgecolor='black', linewidth=linewidth, color=color)
    
    ax.set_xlabel('Row Density (fraction kept)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Number of Rows', fontweight='bold', fontsize=12)
    ax.set_title('Row Density Distributions Across Layers', fontweight='bold', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(exp_dir, 'mask_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison: {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python view_mask_patterns.py <experiment_name> [layer_idx]")
        print("\nExamples:")
        print("  python view_mask_patterns.py m370m_ssm50_mask 31")
        print("  python view_mask_patterns.py m370m_ssm50_mask compare")
        sys.exit(1)
    
    experiment_name = sys.argv[1]
    base_dir = "./experiments"
    exp_path = os.path.join(base_dir, experiment_name)
    
    if not os.path.exists(exp_path):
        print(f"❌ Experiment not found: {exp_path}")
        sys.exit(1)
    
    # Find run directory
    run_dirs = [d for d in os.listdir(exp_path) if os.path.isdir(os.path.join(exp_path, d))]
    if not run_dirs:
        print(f"❌ No run directories found in {exp_path}")
        sys.exit(1)
    
    run_dir = os.path.join(exp_path, run_dirs[0])
    
    if len(sys.argv) >= 3:
        if sys.argv[2].lower() == 'compare':
            # Compare multiple layers
            compare_layers(run_dir)
        else:
            # Analyze specific layer
            layer_idx = int(sys.argv[2])
            layer_path = os.path.join(run_dir, "overlap", f"layer{layer_idx:02d}")
            
            if not os.path.exists(layer_path):
                print(f"❌ Layer directory not found: {layer_path}")
                sys.exit(1)
            
            result = analyze_layer_mask(layer_path, layer_idx)
            
            if result:
                # Create visualization
                output_path = os.path.join(run_dir, f'mask_layer_{layer_idx}.png')
                visualize_mask(result['mask'], layer_idx, output_path)
    else:
        # Default: analyze layers 31 and 34
        print("No layer specified, analyzing layers 31 and 34...")
        compare_layers(run_dir, layers_to_compare=[0, 1, 10, 20, 31, 34, 47])


if __name__ == "__main__":
    main()
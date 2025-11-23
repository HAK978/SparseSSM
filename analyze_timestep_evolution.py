"""
Timestep Evolution Analysis for SparseSSM Pruning Masks

Analyzes how pruning masks evolve across timesteps to identify:
1. When structural patterns emerge
2. What kind of patterns (row-wise, column-wise, spatial)
3. Consistency of patterns across timesteps
4. Convergence behavior

Usage:
    python analyze_timestep_evolution.py <timestep_analysis_dir> [--layer LAYER]

Example:
    python analyze_timestep_evolution.py experiments/m370m_timestep_analysis/2025-XX-XX_XX-XX-XX/timestep_analysis --layer 0
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import json
import argparse
from pathlib import Path


def load_timestep_masks(layer_dir):
    """Load all saved timestep masks for a layer."""
    timestep_dir = os.path.join(layer_dir, "timestep_masks")

    if not os.path.exists(timestep_dir):
        print(f"❌ No timestep_masks directory found in {layer_dir}")
        return None, None

    # Find all mask files
    mask_files = sorted(glob.glob(os.path.join(timestep_dir, "mask_t*.pt")))
    meta_files = sorted(glob.glob(os.path.join(timestep_dir, "mask_t*.json")))

    if not mask_files:
        print(f"❌ No mask files found in {timestep_dir}")
        return None, None

    print(f"✓ Found {len(mask_files)} timestep masks")

    # Load masks and metadata
    masks = []
    metadata = []
    timesteps = []

    for mask_path, meta_path in zip(mask_files, meta_files):
        # Extract timestep from filename
        t = int(os.path.basename(mask_path).split('_t')[1].split('.pt')[0])
        timesteps.append(t)

        # Load mask
        mask = torch.load(mask_path, weights_only=True)
        masks.append(mask.numpy())

        # Load metadata
        with open(meta_path, 'r') as f:
            meta = json.load(f)
            metadata.append(meta)

    return {
        'masks': masks,  # List of (D, N) boolean arrays
        'metadata': metadata,
        'timesteps': timesteps,
        'shape': masks[0].shape
    }, timestep_dir


def analyze_structural_evolution(data):
    """Analyze how structural patterns evolve over timesteps."""
    masks = data['masks']
    timesteps = data['timesteps']
    D, N = data['shape']

    num_t = len(timesteps)

    # Track various metrics over time
    metrics = {
        'timesteps': timesteps,
        'row_structure': [],  # How many rows are fully pruned/kept
        'col_structure': [],  # How many cols are fully pruned/kept
        'block_structure': [], # Block-level patterns
        'row_sparsity_std': [], # Variability in row sparsity
        'col_sparsity_std': [], # Variability in col sparsity
    }

    for i, mask in enumerate(masks):
        pruned = (~mask).astype(float)  # 1=pruned, 0=kept

        # Row-level structure
        row_sparsity = pruned.mean(axis=1)
        rows_fully_pruned = (row_sparsity == 1.0).sum()
        rows_fully_kept = (row_sparsity == 0.0).sum()
        metrics['row_structure'].append({
            'fully_pruned': int(rows_fully_pruned),
            'fully_kept': int(rows_fully_kept),
            'mixed': int(D - rows_fully_pruned - rows_fully_kept)
        })
        metrics['row_sparsity_std'].append(float(row_sparsity.std()))

        # Column-level structure
        col_sparsity = pruned.mean(axis=0)
        cols_fully_pruned = (col_sparsity == 1.0).sum()
        cols_fully_kept = (col_sparsity == 0.0).sum()
        metrics['col_structure'].append({
            'fully_pruned': int(cols_fully_pruned),
            'fully_kept': int(cols_fully_kept),
            'mixed': int(N - cols_fully_pruned - cols_fully_kept)
        })
        metrics['col_sparsity_std'].append(float(col_sparsity.std()))

        # Block-level structure (divide into 4x4 blocks)
        block_size_row = D // 4
        block_size_col = max(1, N // 4)
        block_sparsities = []
        for bi in range(4):
            for bj in range(min(4, N)):
                r_start = bi * block_size_row
                r_end = min((bi + 1) * block_size_row, D)
                c_start = bj * block_size_col
                c_end = min((bj + 1) * block_size_col, N)

                if r_end > r_start and c_end > c_start:
                    block = pruned[r_start:r_end, c_start:c_end]
                    block_sparsities.append(block.mean())

        metrics['block_structure'].append({
            'mean': float(np.mean(block_sparsities)),
            'std': float(np.std(block_sparsities))
        })

    return metrics


def plot_evolution(data, metrics, output_dir, layer_idx):
    """Create comprehensive visualization of mask evolution."""
    masks = data['masks']
    timesteps = data['timesteps']
    D, N = data['shape']

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # ===== PLOT 1: Mask Evolution Over Time =====
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    sample_indices = np.linspace(0, len(masks)-1, 12, dtype=int)

    for idx, ax_idx in enumerate(sample_indices):
        ax = axes[idx // 4, idx % 4]
        mask = masks[ax_idx]
        pruned = (~mask).astype(float)

        im = ax.imshow(pruned, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        ax.set_title(f't={timesteps[ax_idx]} ({timesteps[ax_idx]/max(timesteps)*100:.1f}%)',
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('State Dim (N)')
        ax.set_ylabel('Model Dim (D)')

    plt.colorbar(im, ax=axes, label='Pruned (1) vs Kept (0)', fraction=0.046, pad=0.04)
    plt.suptitle(f'Layer {layer_idx}: Mask Evolution Across Timesteps',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'layer{layer_idx:02d}_mask_evolution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: layer{layer_idx:02d}_mask_evolution.png")

    # ===== PLOT 2: Structural Metrics Over Time =====
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Row structure evolution
    ax = axes[0, 0]
    row_fully_pruned = [r['fully_pruned'] for r in metrics['row_structure']]
    row_fully_kept = [r['fully_kept'] for r in metrics['row_structure']]
    row_mixed = [r['mixed'] for r in metrics['row_structure']]
    ax.plot(timesteps, row_fully_pruned, 'o-', label='Fully Pruned Rows', linewidth=2)
    ax.plot(timesteps, row_fully_kept, 's-', label='Fully Kept Rows', linewidth=2)
    ax.plot(timesteps, row_mixed, '^-', label='Mixed Rows', linewidth=2)
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('Row Structure Evolution', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # Column structure evolution
    ax = axes[0, 1]
    col_fully_pruned = [c['fully_pruned'] for c in metrics['col_structure']]
    col_fully_kept = [c['fully_kept'] for c in metrics['col_structure']]
    col_mixed = [c['mixed'] for c in metrics['col_structure']]
    ax.plot(timesteps, col_fully_pruned, 'o-', label='Fully Pruned Cols', linewidth=2)
    ax.plot(timesteps, col_fully_kept, 's-', label='Fully Kept Cols', linewidth=2)
    ax.plot(timesteps, col_mixed, '^-', label='Mixed Cols', linewidth=2)
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('Column Structure Evolution', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # Sparsity variability
    ax = axes[0, 2]
    ax.plot(timesteps, metrics['row_sparsity_std'], 'o-', label='Row Sparsity Std', linewidth=2)
    ax.plot(timesteps, metrics['col_sparsity_std'], 's-', label='Col Sparsity Std', linewidth=2)
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Standard Deviation', fontweight='bold')
    ax.set_title('Sparsity Variability', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # Block structure variability
    ax = axes[1, 0]
    block_std = [b['std'] for b in metrics['block_structure']]
    ax.plot(timesteps, block_std, 'o-', linewidth=2, color='purple')
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Block Sparsity Std Dev', fontweight='bold')
    ax.set_title('Block-Level Structure Heterogeneity', fontweight='bold')
    ax.grid(alpha=0.3)

    # Zoom into first 500 timesteps for row structure
    ax = axes[1, 1]
    early_mask = np.array(timesteps) <= 500
    if early_mask.any():
        ax.plot(np.array(timesteps)[early_mask], np.array(row_fully_pruned)[early_mask],
                'o-', label='Fully Pruned Rows', linewidth=2)
        ax.plot(np.array(timesteps)[early_mask], np.array(row_fully_kept)[early_mask],
                's-', label='Fully Kept Rows', linewidth=2)
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Count', fontweight='bold')
        ax.set_title('Row Structure (Early Timesteps)', fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)

    # Cumulative change detection
    ax = axes[1, 2]
    if len(masks) > 1:
        changes = []
        for i in range(1, len(masks)):
            diff = (masks[i] != masks[i-1]).sum()
            changes.append(diff)
        ax.plot(timesteps[1:], changes, 'o-', linewidth=2, color='red')
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Number of Changed Elements', fontweight='bold')
        ax.set_title('Mask Stability (Changes from Previous)', fontweight='bold')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'layer{layer_idx:02d}_structural_evolution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: layer{layer_idx:02d}_structural_evolution.png")

    # ===== PLOT 3: Column-wise Evolution (Important for SSM) =====
    fig, ax = plt.subplots(figsize=(16, 8))

    # Extract column sparsity over time
    col_sparsity_matrix = np.zeros((len(masks), N))
    for i, mask in enumerate(masks):
        pruned = (~mask).astype(float)
        col_sparsity_matrix[i, :] = pruned.mean(axis=0) * 100

    im = ax.imshow(col_sparsity_matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
    ax.set_xlabel('State Dimension (Column)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Timestep', fontsize=12, fontweight='bold')
    ax.set_title(f'Layer {layer_idx}: Column Sparsity Evolution', fontsize=14, fontweight='bold')
    ax.set_yticks(range(0, len(timesteps), max(1, len(timesteps)//10)))
    ax.set_yticklabels([timesteps[i] for i in range(0, len(timesteps), max(1, len(timesteps)//10))])
    plt.colorbar(im, ax=ax, label='% Pruned')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'layer{layer_idx:02d}_column_evolution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: layer{layer_idx:02d}_column_evolution.png")


def detect_pattern_emergence(data, metrics, output_dir, layer_idx):
    """Detect when specific patterns emerge."""
    timesteps = data['timesteps']

    # Analyze when structure "stabilizes"
    row_fully_pruned = np.array([r['fully_pruned'] for r in metrics['row_structure']])
    col_fully_pruned = np.array([c['fully_pruned'] for c in metrics['col_structure']])

    # Find inflection points (when rate of change decreases)
    if len(row_fully_pruned) > 10:
        row_changes = np.diff(row_fully_pruned)
        col_changes = np.diff(col_fully_pruned)

        # Find when changes drop below 10% of max change
        row_threshold = 0.1 * np.abs(row_changes).max() if row_changes.size > 0 else 0
        col_threshold = 0.1 * np.abs(col_changes).max() if col_changes.size > 0 else 0

        row_stable = np.where(np.abs(row_changes) < row_threshold)[0]
        col_stable = np.where(np.abs(col_changes) < col_threshold)[0]

        row_stable_t = timesteps[row_stable[0]] if len(row_stable) > 0 else timesteps[-1]
        col_stable_t = timesteps[col_stable[0]] if len(col_stable) > 0 else timesteps[-1]

        print(f"\n{'='*70}")
        print(f"PATTERN EMERGENCE ANALYSIS - Layer {layer_idx}")
        print(f"{'='*70}")
        print(f"Row structure stabilizes around: t={row_stable_t} ({row_stable_t/max(timesteps)*100:.1f}%)")
        print(f"Column structure stabilizes around: t={col_stable_t} ({col_stable_t/max(timesteps)*100:.1f}%)")
        print()

        # Save to file
        emergence = {
            "layer": layer_idx,
            "row_structure_stable_at": int(row_stable_t),
            "row_structure_stable_pct": float(row_stable_t / max(timesteps) * 100),
            "col_structure_stable_at": int(col_stable_t),
            "col_structure_stable_pct": float(col_stable_t / max(timesteps) * 100),
            "final_row_fully_pruned": int(row_fully_pruned[-1]),
            "final_col_fully_pruned": int(col_fully_pruned[-1]),
        }

        with open(os.path.join(output_dir, f'layer{layer_idx:02d}_pattern_emergence.json'), 'w') as f:
            json.dump(emergence, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze timestep evolution of SSM pruning masks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("timestep_dir", help="Path to timestep_analysis directory")
    parser.add_argument("--layer", type=int, default=None, help="Specific layer to analyze (default: all)")
    parser.add_argument("--output", default=None, help="Output directory (default: same as input)")

    args = parser.parse_args()

    timestep_dir = args.timestep_dir
    if not os.path.exists(timestep_dir):
        print(f"❌ Directory not found: {timestep_dir}")
        return

    output_dir = args.output or os.path.join(os.path.dirname(timestep_dir), "timestep_visualizations")
    os.makedirs(output_dir, exist_ok=True)

    # Find all layer directories
    layer_dirs = sorted(glob.glob(os.path.join(timestep_dir, "layer*")))
    layer_dirs = [d for d in layer_dirs if os.path.isdir(d)]

    if not layer_dirs:
        print(f"❌ No layer directories found in {timestep_dir}")
        return

    print(f"\n{'='*70}")
    print("TIMESTEP EVOLUTION ANALYSIS")
    print(f"{'='*70}")
    print(f"Found {len(layer_dirs)} layers\n")

    # Filter by specific layer if requested
    if args.layer is not None:
        layer_dirs = [d for d in layer_dirs if f"layer{args.layer:02d}" in d]
        if not layer_dirs:
            print(f"❌ Layer {args.layer} not found")
            return

    # Analyze each layer
    for layer_dir in layer_dirs:
        layer_name = os.path.basename(layer_dir)
        layer_idx = int(layer_name.replace("layer", ""))

        print(f"\n{'='*70}")
        print(f"Analyzing {layer_name}")
        print(f"{'='*70}")

        data, _ = load_timestep_masks(layer_dir)
        if data is None:
            continue

        # Analyze structural evolution
        metrics = analyze_structural_evolution(data)

        # Create visualizations
        plot_evolution(data, metrics, output_dir, layer_idx)

        # Detect pattern emergence
        detect_pattern_emergence(data, metrics, output_dir, layer_idx)

    print(f"\n{'='*70}")
    print(f"✅ Analysis complete! Results saved to: {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

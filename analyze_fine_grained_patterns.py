"""
Fine-Grained Pattern Analysis for Full-Resolution Timestep Data

Analyzes all 2048 timesteps to find:
1. Change point detection - when do sudden shifts occur?
2. Element-level evolution - which elements flip at which timestep?
3. Burst detection - do changes happen smoothly or in bursts?
4. Critical timesteps - which timesteps matter most?
5. Convergence rate analysis
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import json
from collections import defaultdict
import argparse


def load_all_masks(layer_dir):
    """Load all timestep masks for a layer."""
    mask_dir = os.path.join(layer_dir, "timestep_masks")
    mask_files = sorted(glob.glob(os.path.join(mask_dir, "mask_t*.pt")))

    masks = []
    timesteps = []

    for mask_file in mask_files:
        t = int(mask_file.split('_t')[1].split('.pt')[0])
        mask = torch.load(mask_file, weights_only=True).numpy()
        masks.append(mask)
        timesteps.append(t)

    return np.array(masks), np.array(timesteps)


def analyze_change_points(masks, timesteps):
    """Detect when significant changes occur."""
    changes = []

    for i in range(1, len(masks)):
        # Count how many elements changed
        diff = (masks[i] != masks[i-1]).sum()
        changes.append(diff)

    changes = np.array(changes)

    # Find peaks (timesteps with unusually high change)
    mean_change = changes.mean()
    std_change = changes.std()
    threshold = mean_change + 2 * std_change

    critical_timesteps = []
    for i, change in enumerate(changes):
        if change > threshold:
            critical_timesteps.append({
                'timestep': timesteps[i+1],
                'elements_changed': int(change),
                'z_score': float((change - mean_change) / std_change)
            })

    return changes, critical_timesteps


def analyze_element_evolution(masks, timesteps):
    """Track when each element changes for the first/last time."""
    n_rows, n_cols = masks[0].shape

    first_pruned = np.full((n_rows, n_cols), -1, dtype=int)  # -1 = never pruned
    last_changed = np.full((n_rows, n_cols), -1, dtype=int)
    flip_count = np.zeros((n_rows, n_cols), dtype=int)

    for i in range(len(masks)):
        if i == 0:
            continue

        changed = masks[i] != masks[i-1]
        newly_pruned = changed & (~masks[i])

        # Track first time pruned
        first_pruned[newly_pruned & (first_pruned == -1)] = timesteps[i]

        # Track last change
        last_changed[changed] = timesteps[i]

        # Count flips
        flip_count[changed] += 1

    return {
        'first_pruned': first_pruned,
        'last_changed': last_changed,
        'flip_count': flip_count
    }


def analyze_convergence(masks, timesteps):
    """Measure convergence to final mask over time."""
    final_mask = masks[-1]

    jaccard_similarity = []
    hamming_distance = []

    for mask in masks:
        # Jaccard similarity
        intersection = (mask & final_mask).sum()
        union = (mask | final_mask).sum()
        jaccard = intersection / union if union > 0 else 0
        jaccard_similarity.append(jaccard)

        # Hamming distance
        hamming = (mask != final_mask).sum()
        hamming_distance.append(hamming)

    return np.array(jaccard_similarity), np.array(hamming_distance)


def detect_bursts(changes, timesteps, window=10):
    """Detect burst periods where many changes happen."""
    # Smooth changes with moving average
    smoothed = np.convolve(changes, np.ones(window)/window, mode='valid')

    # Find regions above threshold
    threshold = smoothed.mean() + smoothed.std()
    bursts = []

    in_burst = False
    burst_start = None

    for i, val in enumerate(smoothed):
        if val > threshold and not in_burst:
            in_burst = True
            burst_start = i
        elif val <= threshold and in_burst:
            in_burst = False
            bursts.append({
                'start': int(timesteps[burst_start]),
                'end': int(timesteps[i]),
                'duration': int(timesteps[i] - timesteps[burst_start]),
                'intensity': float(smoothed[burst_start:i].mean())
            })

    return bursts


def analyze_row_col_evolution(masks, timesteps):
    """Track row and column sparsity evolution at high resolution."""
    row_sparsity = []
    col_sparsity = []

    for mask in masks:
        # Row sparsity (% pruned per row)
        row_sparsity.append((~mask).mean(axis=1) * 100)
        # Column sparsity (% pruned per column)
        col_sparsity.append((~mask).mean(axis=0) * 100)

    row_sparsity = np.array(row_sparsity)  # (n_timesteps, 2048)
    col_sparsity = np.array(col_sparsity)  # (n_timesteps, 16)

    return row_sparsity, col_sparsity


def find_critical_transitions(row_sparsity, col_sparsity, timesteps):
    """Find timesteps where rows/columns cross important thresholds."""
    transitions = {
        'rows_fully_pruned': [],  # Row becomes 100% pruned
        'rows_half_pruned': [],   # Row crosses 50%
        'cols_half_pruned': []    # Column crosses 50%
    }

    # Check each row
    for row_idx in range(row_sparsity.shape[1]):
        row_series = row_sparsity[:, row_idx]

        # Find when it crosses 50%
        for i in range(1, len(row_series)):
            if row_series[i-1] < 50 <= row_series[i]:
                transitions['rows_half_pruned'].append({
                    'row': int(row_idx),
                    'timestep': int(timesteps[i]),
                    'sparsity': float(row_series[i])
                })
                break

        # Find when it reaches 100%
        for i in range(1, len(row_series)):
            if row_series[i] == 100 and row_series[i-1] < 100:
                transitions['rows_fully_pruned'].append({
                    'row': int(row_idx),
                    'timestep': int(timesteps[i])
                })
                break

    # Check each column
    for col_idx in range(col_sparsity.shape[1]):
        col_series = col_sparsity[:, col_idx]

        for i in range(1, len(col_series)):
            if col_series[i-1] < 50 <= col_series[i]:
                transitions['cols_half_pruned'].append({
                    'col': int(col_idx),
                    'timestep': int(timesteps[i]),
                    'sparsity': float(col_series[i])
                })
                break

    return transitions


def create_visualizations(masks, timesteps, changes, jaccard, hamming,
                         row_sparsity, col_sparsity, output_dir, layer_idx):
    """Create detailed visualizations."""

    # 1. Change rate over time
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))

    ax = axes[0]
    ax.plot(timesteps[1:], changes, linewidth=0.5, alpha=0.7)
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('# Elements Changed', fontsize=12)
    ax.set_title(f'Layer {layer_idx}: Rate of Change Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axvline(10, color='red', linestyle='--', linewidth=2, label='Previously identified row stabilization')
    ax.legend()

    # 2. Convergence to final mask
    ax = axes[1]
    ax.plot(timesteps, jaccard * 100, label='Jaccard Similarity', linewidth=2)
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Similarity to Final Mask (%)', fontsize=12)
    ax.set_title('Convergence to Final Mask', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(90, color='red', linestyle=':', alpha=0.5, label='90% threshold')
    ax.axhline(95, color='orange', linestyle=':', alpha=0.5, label='95% threshold')
    ax.legend()

    # 3. Hamming distance
    ax = axes[2]
    ax.plot(timesteps, hamming, linewidth=2, color='purple')
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Hamming Distance to Final', fontsize=12)
    ax.set_title('Distance from Final Mask', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'layer{layer_idx:02d}_change_analysis.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Row evolution heatmap (sample of rows)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Sample every 100th row
    row_sample = row_sparsity[:, ::100]

    ax = axes[0]
    im = ax.imshow(row_sample.T, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=100)
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Row (sampled every 100)', fontsize=12)
    ax.set_title('Row Sparsity Evolution', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Sparsity (%)')

    # All columns
    ax = axes[1]
    im = ax.imshow(col_sparsity.T, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=100)
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Column (State Dimension)', fontsize=12)
    ax.set_title('Column Sparsity Evolution (All 16)', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Sparsity (%)')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'layer{layer_idx:02d}_rowcol_evolution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  💾 Saved: layer{layer_idx:02d}_change_analysis.png")
    print(f"  💾 Saved: layer{layer_idx:02d}_rowcol_evolution.png")


def main():
    parser = argparse.ArgumentParser(description='Fine-grained pattern analysis')
    parser.add_argument('layer_dir', type=str, help='Path to layer directory with timestep_masks/')
    parser.add_argument('--layer', type=int, required=True, help='Layer index')

    args = parser.parse_args()

    print("="*70)
    print("FINE-GRAINED TIMESTEP PATTERN ANALYSIS")
    print("="*70)
    print()

    # Load all masks
    print(f"Loading masks from {args.layer_dir}...")
    masks, timesteps = load_all_masks(args.layer_dir)
    print(f"✓ Loaded {len(masks)} timestep masks")
    print()

    # Analysis 1: Change points
    print("="*70)
    print("1. CHANGE POINT DETECTION")
    print("="*70)
    changes, critical_timesteps = analyze_change_points(masks, timesteps)
    print(f"Mean changes per timestep: {changes.mean():.1f}")
    print(f"Max changes in a single timestep: {changes.max()}")
    print(f"Found {len(critical_timesteps)} critical timesteps (>2σ):")
    for ct in critical_timesteps[:10]:  # Show top 10
        print(f"  t={ct['timestep']:4d}: {ct['elements_changed']:5d} changes (z={ct['z_score']:.2f})")
    print()

    # Analysis 2: Element evolution
    print("="*70)
    print("2. ELEMENT-LEVEL EVOLUTION")
    print("="*70)
    elem_stats = analyze_element_evolution(masks, timesteps)

    first_pruned = elem_stats['first_pruned']
    flip_count = elem_stats['flip_count']

    # Stats on when elements first get pruned
    pruned_mask = first_pruned >= 0
    if pruned_mask.any():
        pruned_timesteps = first_pruned[pruned_mask]
        print(f"First element pruned at: t={pruned_timesteps.min()}")
        print(f"Last element first-pruned at: t={pruned_timesteps.max()}")
        print(f"Median first-prune time: t={np.median(pruned_timesteps):.0f}")

    # Flip statistics
    print(f"\nElement flip statistics:")
    print(f"  Never flipped: {(flip_count == 0).sum()} elements")
    print(f"  Flipped once: {(flip_count == 1).sum()} elements")
    print(f"  Flipped multiple times: {(flip_count > 1).sum()} elements")
    print(f"  Max flips: {flip_count.max()}")
    print()

    # Analysis 3: Convergence
    print("="*70)
    print("3. CONVERGENCE ANALYSIS")
    print("="*70)
    jaccard, hamming = analyze_convergence(masks, timesteps)

    # Find when similarity crosses thresholds
    for threshold in [0.90, 0.95, 0.99]:
        idx = np.where(jaccard >= threshold)[0]
        if len(idx) > 0:
            t = timesteps[idx[0]]
            pct = (t / 2047) * 100
            print(f"  Reaches {threshold*100:.0f}% similarity at t={t} ({pct:.1f}% of sequence)")
    print()

    # Analysis 4: Bursts
    print("="*70)
    print("4. BURST DETECTION")
    print("="*70)
    bursts = detect_bursts(changes, timesteps, window=10)
    print(f"Found {len(bursts)} burst periods:")
    for i, burst in enumerate(bursts[:5]):  # Show top 5
        print(f"  Burst {i+1}: t={burst['start']} to t={burst['end']} " +
              f"(duration={burst['duration']}, intensity={burst['intensity']:.1f})")
    print()

    # Analysis 5: Row/Col evolution
    print("="*70)
    print("5. ROW/COLUMN TRANSITION ANALYSIS")
    print("="*70)
    row_sparsity, col_sparsity = analyze_row_col_evolution(masks, timesteps)
    transitions = find_critical_transitions(row_sparsity, col_sparsity, timesteps)

    print(f"Rows that become fully pruned: {len(transitions['rows_fully_pruned'])}")
    if transitions['rows_fully_pruned']:
        first_full = min(t['timestep'] for t in transitions['rows_fully_pruned'])
        last_full = max(t['timestep'] for t in transitions['rows_fully_pruned'])
        print(f"  First fully-pruned row at: t={first_full}")
        print(f"  Last fully-pruned row at: t={last_full}")

    print(f"\nRows crossing 50% threshold: {len(transitions['rows_half_pruned'])}")
    if transitions['rows_half_pruned']:
        row_50_times = [t['timestep'] for t in transitions['rows_half_pruned']]
        print(f"  First row >50% at: t={min(row_50_times)}")
        print(f"  Last row >50% at: t={max(row_50_times)}")
        print(f"  Median: t={np.median(row_50_times):.0f}")

    print(f"\nColumns crossing 50% threshold: {len(transitions['cols_half_pruned'])}")
    if transitions['cols_half_pruned']:
        col_50_times = [t['timestep'] for t in transitions['cols_half_pruned']]
        print(f"  First column >50% at: t={min(col_50_times)}")
        print(f"  Last column >50% at: t={max(col_50_times)}")
    print()

    # Save detailed results
    output_dir = os.path.join(os.path.dirname(args.layer_dir), "fine_grained_analysis")
    os.makedirs(output_dir, exist_ok=True)

    results = {
        'layer': args.layer,
        'n_timesteps': len(timesteps),
        'critical_timesteps': critical_timesteps,
        'bursts': bursts,
        'transitions': transitions,
        'convergence': {
            'timesteps_to_90pct': int(timesteps[np.where(jaccard >= 0.90)[0][0]]) if (jaccard >= 0.90).any() else None,
            'timesteps_to_95pct': int(timesteps[np.where(jaccard >= 0.95)[0][0]]) if (jaccard >= 0.95).any() else None,
            'timesteps_to_99pct': int(timesteps[np.where(jaccard >= 0.99)[0][0]]) if (jaccard >= 0.99).any() else None,
        },
        'flip_statistics': {
            'never_flipped': int((flip_count == 0).sum()),
            'flipped_once': int((flip_count == 1).sum()),
            'flipped_multiple': int((flip_count > 1).sum()),
            'max_flips': int(flip_count.max())
        }
    }

    results_path = os.path.join(output_dir, f'layer{args.layer:02d}_fine_grained_analysis.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"💾 Saved results: {results_path}")

    # Create visualizations
    print("\nGenerating visualizations...")
    create_visualizations(masks, timesteps, changes, jaccard, hamming,
                         row_sparsity, col_sparsity, output_dir, args.layer)

    print()
    print("="*70)
    print(f"✅ Analysis complete! Results saved to {output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()

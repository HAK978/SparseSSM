"""
Visualize all timestep masks (.pt files) in a directory.

Creates:
1. Animation showing mask evolution over time
2. Grid visualization of masks at key timesteps
3. Heatmap showing which elements change when
4. Element flip frequency heatmap
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import seaborn as sns
import glob
import os
import argparse
from tqdm import tqdm


def load_all_masks(mask_dir):
    """Load all .pt mask files from directory."""
    mask_files = sorted(glob.glob(os.path.join(mask_dir, "mask_t*.pt")))

    masks = []
    timesteps = []

    print(f"Loading {len(mask_files)} mask files...")
    for mask_file in tqdm(mask_files):
        t = int(mask_file.split('_t')[1].split('.pt')[0])
        mask = torch.load(mask_file, weights_only=True).numpy()
        masks.append(~mask)  # Invert so pruned=True (1=black in visualization)
        timesteps.append(t)

    return np.array(masks), np.array(timesteps)


def create_animation(masks, timesteps, output_path, fps=10):
    """Create animated GIF showing mask evolution."""
    print(f"\nCreating animation with {len(masks)} frames...")

    fig, ax = plt.subplots(figsize=(12, 6))

    # Initial mask
    im = ax.imshow(masks[0], cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
    title = ax.set_title(f'Timestep: {timesteps[0]} (0.0%)', fontsize=14, fontweight='bold')
    ax.set_xlabel('State Dimension (Column)', fontsize=12)
    ax.set_ylabel('A_log Index (Row)', fontsize=12)
    plt.colorbar(im, ax=ax, label='Pruned (1) / Kept (0)')

    # Downsample for faster animation (every Nth frame)
    skip = max(1, len(masks) // 200)  # Max 200 frames for reasonable file size

    def update(frame_idx):
        idx = frame_idx * skip
        if idx >= len(masks):
            idx = len(masks) - 1

        im.set_array(masks[idx])
        pct = (timesteps[idx] / timesteps[-1]) * 100
        title.set_text(f'Timestep: {timesteps[idx]} ({pct:.1f}%)')
        return [im, title]

    n_frames = min(200, len(masks) // skip)

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=1000//fps, blit=True
    )

    # Save as GIF
    writer = PillowWriter(fps=fps)
    anim.save(output_path, writer=writer)
    plt.close()

    print(f"  💾 Saved: {os.path.basename(output_path)}")


def create_grid_visualization(masks, timesteps, output_path, n_snapshots=20):
    """Create grid showing masks at evenly-spaced timesteps."""
    print(f"\nCreating grid visualization with {n_snapshots} snapshots...")

    # Select evenly spaced indices
    indices = np.linspace(0, len(masks)-1, n_snapshots, dtype=int)

    # Calculate grid dimensions
    ncols = 5
    nrows = (n_snapshots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4*nrows))
    axes = axes.flatten()

    for i, idx in enumerate(indices):
        ax = axes[i]
        ax.imshow(masks[idx], cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        pct = (timesteps[idx] / timesteps[-1]) * 100
        sparsity = masks[idx].mean() * 100
        ax.set_title(f't={timesteps[idx]} ({pct:.1f}%)\nSparsity: {sparsity:.1f}%',
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('Col', fontsize=8)
        ax.set_ylabel('Row', fontsize=8)
        ax.tick_params(labelsize=6)

    # Hide extra subplots
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')

    plt.suptitle('Mask Evolution Over Time', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  💾 Saved: {os.path.basename(output_path)}")


def create_change_heatmap(masks, timesteps, output_path):
    """Create heatmap showing when each element changes."""
    print(f"\nCreating change detection heatmap...")

    # Calculate where changes occur
    changes = np.zeros(masks[0].shape, dtype=int)

    # For each element, record the timestep of its last change
    last_change = np.zeros(masks[0].shape, dtype=int)

    for i in range(1, len(masks)):
        changed = (masks[i] != masks[i-1])
        last_change[changed] = timesteps[i]
        changes[changed] += 1

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Plot 1: Last change timestep
    ax = axes[0]
    im1 = ax.imshow(last_change, cmap='viridis', aspect='auto')
    ax.set_title('Last Change Timestep for Each Element', fontsize=14, fontweight='bold')
    ax.set_xlabel('State Dimension (Column)', fontsize=12)
    ax.set_ylabel('A_log Index (Row)', fontsize=12)
    plt.colorbar(im1, ax=ax, label='Timestep')

    # Plot 2: Number of changes
    ax = axes[1]
    im2 = ax.imshow(changes, cmap='plasma', aspect='auto')
    ax.set_title('Number of Times Each Element Changed', fontsize=14, fontweight='bold')
    ax.set_xlabel('State Dimension (Column)', fontsize=12)
    ax.set_ylabel('A_log Index (Row)', fontsize=12)
    plt.colorbar(im2, ax=ax, label='# Changes')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  💾 Saved: {os.path.basename(output_path)}")
    print(f"    Max changes per element: {changes.max()}")
    print(f"    Elements that never changed: {(changes == 0).sum()}")


def create_temporal_heatmap(masks, timesteps, output_path, sample_rows=100):
    """Create heatmap showing temporal evolution of sampled rows."""
    print(f"\nCreating temporal evolution heatmap...")

    # Sample rows evenly
    n_rows = masks[0].shape[0]
    row_indices = np.linspace(0, n_rows-1, sample_rows, dtype=int)

    # Sample timesteps to make visualization manageable
    max_timesteps_display = 500
    if len(masks) > max_timesteps_display:
        t_indices = np.linspace(0, len(masks)-1, max_timesteps_display, dtype=int)
        masks_sampled = masks[t_indices]
        timesteps_sampled = timesteps[t_indices]
    else:
        masks_sampled = masks
        timesteps_sampled = timesteps
        t_indices = np.arange(len(masks))

    # Create one heatmap per column (16 total)
    n_cols = masks[0].shape[1]

    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    axes = axes.flatten()

    for col_idx in range(n_cols):
        ax = axes[col_idx]

        # Extract temporal data for this column
        data = masks_sampled[:, row_indices, col_idx].T  # (sample_rows, timesteps)

        im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        ax.set_title(f'Column {col_idx}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Timestep Index', fontsize=10)
        ax.set_ylabel('Sampled Row', fontsize=10)
        plt.colorbar(im, ax=ax, label='Pruned')

    plt.suptitle('Temporal Evolution per Column (Sampled Rows)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  💾 Saved: {os.path.basename(output_path)}")


def create_statistics_plot(masks, timesteps, output_path):
    """Create plots showing statistics over time."""
    print(f"\nCreating statistics plots...")

    # Calculate statistics per timestep
    overall_sparsity = [m.mean() * 100 for m in masks]
    row_sparsity_mean = [m.mean(axis=1).mean() * 100 for m in masks]
    col_sparsity_mean = [m.mean(axis=0).mean() * 100 for m in masks]

    # Count changes
    changes = [0]
    for i in range(1, len(masks)):
        changes.append((masks[i] != masks[i-1]).sum())

    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Overall sparsity
    ax = axes[0, 0]
    ax.plot(timesteps, overall_sparsity, linewidth=2, color='blue')
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Sparsity (%)', fontsize=12)
    ax.set_title('Overall Sparsity Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(50, color='red', linestyle='--', linewidth=2, label='Target (50%)')
    ax.legend()

    # Plot 2: Row vs Column sparsity
    ax = axes[0, 1]
    ax.plot(timesteps, row_sparsity_mean, linewidth=2, color='green', label='Row (avg)')
    ax.plot(timesteps, col_sparsity_mean, linewidth=2, color='purple', label='Column (avg)')
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Sparsity (%)', fontsize=12)
    ax.set_title('Row vs Column Sparsity', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Plot 3: Change rate
    ax = axes[1, 0]
    ax.plot(timesteps, changes, linewidth=1, color='red', alpha=0.7)
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('# Elements Changed', fontsize=12)
    ax.set_title('Change Rate Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Plot 4: Cumulative changes
    ax = axes[1, 1]
    cumulative_changes = np.cumsum(changes)
    ax.plot(timesteps, cumulative_changes, linewidth=2, color='orange')
    ax.set_xlabel('Timestep', fontsize=12)
    ax.set_ylabel('Cumulative Changes', fontsize=12)
    ax.set_title('Cumulative Element Changes', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  💾 Saved: {os.path.basename(output_path)}")
    print(f"    Final sparsity: {overall_sparsity[-1]:.2f}%")
    print(f"    Total changes: {cumulative_changes[-1]}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize all timestep mask files (.pt) in a directory',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python visualize_all_timestep_masks.py experiments/.../timestep_masks/
        """
    )

    parser.add_argument(
        'mask_dir',
        type=str,
        help='Directory containing mask_t*.pt files'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=10,
        help='Frames per second for animation (default: 10)'
    )
    parser.add_argument(
        '--snapshots',
        type=int,
        default=20,
        help='Number of snapshots in grid visualization (default: 20)'
    )

    args = parser.parse_args()

    if not os.path.exists(args.mask_dir):
        print(f"❌ Error: Directory not found: {args.mask_dir}")
        return

    print("="*70)
    print("TIMESTEP MASK VISUALIZATION")
    print("="*70)

    # Load all masks
    masks, timesteps = load_all_masks(args.mask_dir)
    print(f"✓ Loaded {len(masks)} masks")
    print(f"  Shape: {masks[0].shape}")
    print(f"  Timestep range: {timesteps[0]} to {timesteps[-1]}")

    # Create output directory
    output_dir = args.mask_dir

    # 1. Animation
    anim_path = os.path.join(output_dir, 'mask_evolution_animation.gif')
    create_animation(masks, timesteps, anim_path, fps=args.fps)

    # 2. Grid visualization
    grid_path = os.path.join(output_dir, 'mask_evolution_grid.png')
    create_grid_visualization(masks, timesteps, grid_path, n_snapshots=args.snapshots)

    # 3. Change heatmap
    change_path = os.path.join(output_dir, 'element_changes_heatmap.png')
    create_change_heatmap(masks, timesteps, change_path)

    # 4. Temporal heatmap
    temporal_path = os.path.join(output_dir, 'temporal_evolution_heatmap.png')
    create_temporal_heatmap(masks, timesteps, temporal_path)

    # 5. Statistics
    stats_path = os.path.join(output_dir, 'statistics_over_time.png')
    create_statistics_plot(masks, timesteps, stats_path)

    print()
    print("="*70)
    print(f"✅ All visualizations saved to: {output_dir}")
    print("="*70)
    print("\nCreated files:")
    print("  1. mask_evolution_animation.gif    - Animated mask evolution")
    print("  2. mask_evolution_grid.png         - Grid of key timesteps")
    print("  3. element_changes_heatmap.png     - When elements change")
    print("  4. temporal_evolution_heatmap.png  - Per-column temporal patterns")
    print("  5. statistics_over_time.png        - Sparsity and change statistics")


if __name__ == "__main__":
    main()

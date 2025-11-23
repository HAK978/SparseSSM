"""
Analyze spatial clustering in pruning masks.
Find if specific regions (squares/rectangles) of the matrix are consistently pruned.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from scipy.ndimage import label


def analyze_spatial_clusters(mask, layer_name):
    """
    Analyze spatial clustering in a pruning mask.
    
    Args:
        mask: (D, N) boolean mask (True=keep, False=prune)
        layer_name: Name for plotting
    
    Returns:
        Dictionary of clustering metrics
    """
    pruned = (~mask).cpu().numpy().astype(int)  # 1=pruned, 0=kept
    rows, cols = pruned.shape
    
    # 1. Find connected components (clusters of pruned elements)
    labeled_array, num_clusters = label(pruned)
    
    # Get cluster sizes
    cluster_sizes = []
    for cluster_id in range(1, num_clusters + 1):
        size = (labeled_array == cluster_id).sum()
        cluster_sizes.append(size)
    
    # 2. Check for rectangular regions
    # Divide matrix into blocks and check block sparsity
    block_sizes = [4, 8, 16, 32, 64]  # Different block sizes to test
    block_analysis = {}
    
    for block_size in block_sizes:
        if block_size > rows or block_size > cols:
            continue
            
        block_sparsities = []
        fully_pruned_blocks = 0
        mostly_pruned_blocks = 0  # >90% pruned
        
        for i in range(0, rows - block_size + 1, block_size):
            for j in range(0, cols - block_size + 1, block_size):
                block = pruned[i:i+block_size, j:j+block_size]
                sparsity = block.mean()
                block_sparsities.append(sparsity)
                
                if sparsity == 1.0:
                    fully_pruned_blocks += 1
                elif sparsity > 0.9:
                    mostly_pruned_blocks += 1
        
        block_analysis[block_size] = {
            'mean_sparsity': np.mean(block_sparsities),
            'std_sparsity': np.std(block_sparsities),
            'fully_pruned': fully_pruned_blocks,
            'mostly_pruned': mostly_pruned_blocks,
            'total_blocks': len(block_sparsities)
        }
    
    # 3. Compute spatial autocorrelation
    # Check if neighboring elements tend to have same state
    row_autocorr = []
    for i in range(rows - 1):
        correlation = np.corrcoef(pruned[i, :], pruned[i+1, :])[0, 1]
        if not np.isnan(correlation):
            row_autocorr.append(correlation)
    
    col_autocorr = []
    for j in range(cols - 1):
        correlation = np.corrcoef(pruned[:, j], pruned[:, j+1])[0, 1]
        if not np.isnan(correlation):
            col_autocorr.append(correlation)
    
    results = {
        'layer': layer_name,
        'num_clusters': num_clusters,
        'avg_cluster_size': np.mean(cluster_sizes) if cluster_sizes else 0,
        'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
        'row_autocorr': np.mean(row_autocorr) if row_autocorr else 0,
        'col_autocorr': np.mean(col_autocorr) if col_autocorr else 0,
        'block_analysis': block_analysis
    }
    
    return results, labeled_array


def visualize_spatial_pattern(mask, layer_name, output_dir):
    """Create comprehensive visualization of spatial patterns."""
    pruned = (~mask).cpu().numpy().astype(float)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Full heatmap
    im1 = axes[0, 0].imshow(pruned, cmap='RdYlGn_r', aspect='auto')
    axes[0, 0].set_title(f'{layer_name} - Full Mask')
    axes[0, 0].set_xlabel('State Dimension (N=16)')
    axes[0, 0].set_ylabel('Model Dimension (D=2048)')
    plt.colorbar(im1, ax=axes[0, 0], label='Pruned (1) vs Kept (0)')
    
    # 2. Zoomed view (first 200 rows)
    im2 = axes[0, 1].imshow(pruned[:200, :], cmap='RdYlGn_r', aspect='auto')
    axes[0, 1].set_title(f'{layer_name} - First 200 Rows (Zoomed)')
    axes[0, 1].set_xlabel('State Dimension')
    axes[0, 1].set_ylabel('Model Dimension')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 3. Row-wise sparsity
    row_sparsity = pruned.mean(axis=1) * 100
    axes[0, 2].plot(row_sparsity)
    axes[0, 2].axhline(50, color='r', linestyle='--', label='50% (overall)')
    axes[0, 2].set_xlabel('Row Index')
    axes[0, 2].set_ylabel('Sparsity (%)')
    axes[0, 2].set_title('Row-wise Sparsity Distribution')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Column-wise sparsity
    col_sparsity = pruned.mean(axis=0) * 100
    axes[1, 0].bar(range(16), col_sparsity)
    axes[1, 0].axhline(50, color='r', linestyle='--', label='50%')
    axes[1, 0].set_xlabel('Column Index')
    axes[1, 0].set_ylabel('Sparsity (%)')
    axes[1, 0].set_title('Column-wise Sparsity')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Block sparsity heatmap (divide into 8x8 blocks)
    block_size = 256  # 2048/8 = 256
    n_blocks_row = pruned.shape[0] // block_size
    n_blocks_col = pruned.shape[1] // 2  # 16/2 = 8
    
    block_sparsity = np.zeros((n_blocks_row, n_blocks_col))
    for i in range(n_blocks_row):
        for j in range(n_blocks_col):
            block = pruned[i*block_size:(i+1)*block_size, j*2:(j+1)*2]
            block_sparsity[i, j] = block.mean() * 100
    
    im5 = axes[1, 1].imshow(block_sparsity, cmap='YlOrRd', aspect='auto')
    axes[1, 1].set_title('Block Sparsity (256×2 blocks)')
    axes[1, 1].set_xlabel('Column Block')
    axes[1, 1].set_ylabel('Row Block')
    plt.colorbar(im5, ax=axes[1, 1], label='% Pruned')
    
    # 6. Histogram of block sparsities
    axes[1, 2].hist(block_sparsity.flatten(), bins=20, edgecolor='black')
    axes[1, 2].axvline(50, color='r', linestyle='--', label='50%')
    axes[1, 2].set_xlabel('Block Sparsity (%)')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].set_title('Distribution of Block Sparsities')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{layer_name}_spatial_clusters.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  💾 Saved: {output_path}")


def find_hot_zones(mask, threshold=0.8):
    """
    Find rectangular regions with high pruning rate.
    
    Args:
        mask: (D, N) boolean mask
        threshold: Minimum sparsity to consider a "hot zone"
    
    Returns:
        List of hot zones (row_start, row_end, col_start, col_end, sparsity)
    """
    pruned = (~mask).cpu().numpy().astype(float)
    rows, cols = pruned.shape
    
    hot_zones = []
    
    # Try different window sizes
    for row_window in [64, 128, 256, 512]:
        for col_window in [2, 4, 8]:
            if row_window > rows or col_window > cols:
                continue
            
            for i in range(0, rows - row_window + 1, row_window // 2):
                for j in range(0, cols - col_window + 1, max(1, col_window // 2)):
                    window = pruned[i:i+row_window, j:j+col_window]
                    sparsity = window.mean()
                    
                    if sparsity >= threshold:
                        hot_zones.append({
                            'row_range': (i, i+row_window),
                            'col_range': (j, j+col_window),
                            'sparsity': sparsity,
                            'size': window.size,
                            'num_pruned': int(window.sum())
                        })
    
    # Sort by sparsity
    hot_zones.sort(key=lambda x: x['sparsity'], reverse=True)
    
    return hot_zones[:20]  # Top 20


def main(overlap_dir):
    """Main analysis function."""
    print(f"\n{'='*70}")
    print("SPATIAL CLUSTERING ANALYSIS")
    print(f"{'='*70}\n")
    
    output_dir = os.path.join(os.path.dirname(overlap_dir), "spatial_clustering")
    os.makedirs(output_dir, exist_ok=True)
    
    layer_dirs = sorted(glob.glob(os.path.join(overlap_dir, "layer*")))
    layer_dirs = [d for d in layer_dirs if os.path.isdir(d) and 'layer' in os.path.basename(d)]
    
    if not layer_dirs:
        print(f"❌ No layer directories found in {overlap_dir}")
        return
    
    print(f"Found {len(layer_dirs)} layers\n")
    
    all_results = []
    
    for layer_dir in layer_dirs:
        layer_name = os.path.basename(layer_dir)
        mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
        
        if not os.path.exists(mask_path):
            continue
        
        print(f"Analyzing {layer_name}...")
        mask = torch.load(mask_path, weights_only=True)
        
        # Spatial clustering analysis
        results, labeled = analyze_spatial_clusters(mask, layer_name)
        all_results.append(results)
        
        # Find hot zones
        hot_zones = find_hot_zones(mask, threshold=0.8)
        
        if hot_zones:
            print(f"  Found {len(hot_zones)} high-sparsity regions (>80%)")
            print(f"  Top region: rows {hot_zones[0]['row_range']}, "
                  f"cols {hot_zones[0]['col_range']}, "
                  f"sparsity={hot_zones[0]['sparsity']*100:.1f}%")
        
        # Visualize
        visualize_spatial_pattern(mask, layer_name, output_dir)
        
        # Save results
        results_path = os.path.join(output_dir, f'{layer_name}_clusters.txt')
        with open(results_path, 'w') as f:
            f.write(f"Layer: {layer_name}\n")
            f.write(f"Number of clusters: {results['num_clusters']}\n")
            f.write(f"Avg cluster size: {results['avg_cluster_size']:.1f}\n")
            f.write(f"Max cluster size: {results['max_cluster_size']}\n")
            f.write(f"Row autocorrelation: {results['row_autocorr']:.3f}\n")
            f.write(f"Col autocorrelation: {results['col_autocorr']:.3f}\n")
            f.write("\nBlock Analysis:\n")
            for block_size, stats in results['block_analysis'].items():
                f.write(f"  {block_size}×{block_size} blocks:\n")
                f.write(f"    Fully pruned: {stats['fully_pruned']}/{stats['total_blocks']}\n")
                f.write(f"    Mostly pruned (>90%): {stats['mostly_pruned']}/{stats['total_blocks']}\n")
                f.write(f"    Mean sparsity: {stats['mean_sparsity']*100:.1f}%\n")
                f.write(f"    Std sparsity: {stats['std_sparsity']*100:.1f}%\n")
            
            f.write("\nTop Hot Zones (>80% pruned):\n")
            for i, zone in enumerate(hot_zones[:10]):
                f.write(f"  {i+1}. Rows {zone['row_range']}, Cols {zone['col_range']}: "
                       f"{zone['sparsity']*100:.1f}% pruned ({zone['num_pruned']} params)\n")
    
    # Summary report
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}\n")
    
    summary_path = os.path.join(output_dir, "clustering_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Spatial Clustering Summary\n")
        f.write("="*70 + "\n\n")
        
        for res in all_results:
            f.write(f"{res['layer']}:\n")
            f.write(f"  Clusters: {res['num_clusters']}, "
                   f"Avg size: {res['avg_cluster_size']:.1f}, "
                   f"Max: {res['max_cluster_size']}\n")
            f.write(f"  Autocorr - Row: {res['row_autocorr']:.3f}, "
                   f"Col: {res['col_autocorr']:.3f}\n")
            
            # Report block analysis
            if 16 in res['block_analysis']:
                ba = res['block_analysis'][16]
                f.write(f"  16×16 blocks: {ba['fully_pruned']} fully pruned, "
                       f"{ba['mostly_pruned']} mostly pruned\n")
            f.write("\n")
    
    print(f"✅ Analysis complete! Results saved to {output_dir}")
    print(f"📊 Check *_spatial_clusters.png for visualizations")
    print(f"📝 Check *_clusters.txt for detailed metrics")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python spatial_clustering.py <overlap_dir>")
        print("\nExample:")
        print("  python spatial_clustering.py experiments/m370m_ssm50_mask/.../overlap")
        sys.exit(1)
    
    overlap_dir = sys.argv[1]
    
    if not os.path.exists(overlap_dir):
        print(f"❌ Directory not found: {overlap_dir}")
        sys.exit(1)
    
    main(overlap_dir)
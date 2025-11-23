import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
import json
from collections import defaultdict

def analyze_cross_layer_patterns(experiment_dir):
    """
    Analyze mask patterns across ALL layers to find:
    - Which rows are consistently pruned across layers
    - Which rows are consistently kept across layers
    - Position patterns in the state space
    - Layer-specific vs universal patterns
    """
    
    # Find experiment directory
    run_dirs = glob.glob(os.path.join(experiment_dir, "20*"))
    if not run_dirs:
        print(f"No run directories found in {experiment_dir}")
        return
    
    run_dir = sorted(run_dirs)[-1]
    overlap_dir = os.path.join(run_dir, "overlap")
    
    print("=" * 80)
    print("CROSS-LAYER MASK PATTERN ANALYSIS")
    print("=" * 80)
    print(f"Analyzing: {overlap_dir}\n")
    
    # Load all masks
    all_masks = {}
    all_row_status = {}  # For each layer: row -> "pruned"/"kept"/"mixed"
    
    for layer_id in range(48):
        layer_dir = os.path.join(overlap_dir, f"layer{layer_id:02d}")
        mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
        
        if not os.path.exists(mask_path):
            print(f"⚠️  Layer {layer_id}: mask file not found")
            continue
        
        # Load mask
        mask = torch.load(mask_path)  # Shape: (2048, 16), True=keep, False=prune
        mask_np = mask.numpy().astype(float)
        all_masks[layer_id] = mask_np
        
        # Classify each row
        row_density = mask_np.mean(axis=1)
        status = {}
        for row_idx in range(len(row_density)):
            if row_density[row_idx] == 0.0:
                status[row_idx] = "pruned"
            elif row_density[row_idx] == 1.0:
                status[row_idx] = "kept"
            else:
                status[row_idx] = "mixed"
        
        all_row_status[layer_id] = status
    
    print(f"✓ Loaded masks for {len(all_masks)} layers\n")
    
    # ==================== ANALYSIS 1: Row Frequency Analysis ====================
    print("=" * 80)
    print("ANALYSIS 1: ROW FREQUENCY ACROSS LAYERS")
    print("=" * 80)
    
    row_pruned_count = defaultdict(int)  # How many layers prune this row
    row_kept_count = defaultdict(int)    # How many layers keep this row
    row_mixed_count = defaultdict(int)   # How many layers have this row mixed
    
    for layer_id, status in all_row_status.items():
        for row_idx, state in status.items():
            if state == "pruned":
                row_pruned_count[row_idx] += 1
            elif state == "kept":
                row_kept_count[row_idx] += 1
            else:
                row_mixed_count[row_idx] += 1
    
    # Find universally important/unimportant rows
    num_layers = len(all_masks)
    
    # Rows pruned in ALL layers (universally unimportant)
    universal_pruned = [r for r in range(2048) if row_pruned_count[r] == num_layers]
    
    # Rows kept in ALL layers (universally important)
    universal_kept = [r for r in range(2048) if row_kept_count[r] == num_layers]
    
    # Rows pruned in MOST layers (>75%)
    mostly_pruned = [r for r in range(2048) if row_pruned_count[r] > num_layers * 0.75]
    
    # Rows kept in MOST layers (>75%)
    mostly_kept = [r for r in range(2048) if row_kept_count[r] > num_layers * 0.75]
    
    print(f"\n📊 UNIVERSAL PATTERNS:")
    print(f"   Rows pruned in ALL {num_layers} layers: {len(universal_pruned)}")
    if len(universal_pruned) > 0:
        print(f"      Indices: {universal_pruned[:20]}" + ("..." if len(universal_pruned) > 20 else ""))
    
    print(f"   Rows kept in ALL {num_layers} layers: {len(universal_kept)}")
    if len(universal_kept) > 0:
        print(f"      Indices: {universal_kept[:20]}" + ("..." if len(universal_kept) > 20 else ""))
    
    print(f"\n📊 MOSTLY CONSISTENT PATTERNS (>75% of layers):")
    print(f"   Rows mostly pruned: {len(mostly_pruned)}")
    print(f"   Rows mostly kept: {len(mostly_kept)}")
    
    # Find rows that switch behavior
    volatile_rows = []
    for row_idx in range(2048):
        pruned = row_pruned_count[row_idx]
        kept = row_kept_count[row_idx]
        mixed = row_mixed_count[row_idx]
        
        # Volatile: appears as both pruned AND kept in different layers
        if pruned > 0 and kept > 0:
            volatile_rows.append((row_idx, pruned, kept, mixed))
    
    print(f"\n📊 VOLATILE ROWS (both pruned and kept in different layers): {len(volatile_rows)}")
    if len(volatile_rows) > 0:
        print(f"   Top 10 most volatile:")
        sorted_volatile = sorted(volatile_rows, key=lambda x: min(x[1], x[2]), reverse=True)
        for row, pruned, kept, mixed in sorted_volatile[:10]:
            print(f"      Row {row:4d}: pruned in {pruned:2d} layers, kept in {kept:2d} layers, mixed in {mixed:2d} layers")
    
    # ==================== ANALYSIS 2: Position Bias ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 2: POSITION BIAS IN STATE SPACE")
    print("=" * 80)
    
    # Divide into quarters
    quarters = {
        "Q1 (0-511)": (0, 512),
        "Q2 (512-1023)": (512, 1024),
        "Q3 (1024-1535)": (1024, 1536),
        "Q4 (1536-2047)": (1536, 2048)
    }
    
    print("\nAverage pruning frequency by position:")
    for name, (start, end) in quarters.items():
        avg_pruned = np.mean([row_pruned_count[r] for r in range(start, end)])
        avg_kept = np.mean([row_kept_count[r] for r in range(start, end)])
        print(f"   {name}: Avg {avg_pruned:.1f} layers pruned, {avg_kept:.1f} layers kept")
    
    # ==================== ANALYSIS 3: Per-Layer Structure ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 3: LAYER-BY-LAYER STRUCTURE")
    print("=" * 80)
    
    layer_stats = []
    for layer_id in sorted(all_masks.keys()):
        status = all_row_status[layer_id]
        
        pruned = sum(1 for s in status.values() if s == "pruned")
        kept = sum(1 for s in status.values() if s == "kept")
        mixed = sum(1 for s in status.values() if s == "mixed")
        structured_pct = (pruned + kept) / 2048 * 100
        
        layer_stats.append({
            'layer': layer_id,
            'fully_pruned': pruned,
            'fully_kept': kept,
            'mixed': mixed,
            'structured_pct': structured_pct
        })
        
        if structured_pct > 50:  # Highlight highly structured layers
            print(f"   Layer {layer_id:2d}: {structured_pct:5.1f}% structured "
                  f"({pruned:4d} pruned, {kept:4d} kept, {mixed:4d} mixed)")
    
    # ==================== ANALYSIS 4: Row Index Patterns ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 4: MOST FREQUENTLY PRUNED/KEPT ROWS")
    print("=" * 80)
    
    # Top 20 most frequently pruned rows
    top_pruned = sorted(row_pruned_count.items(), key=lambda x: x[1], reverse=True)[:20]
    print(f"\n📉 Top 20 Most Frequently PRUNED rows:")
    print(f"   {'Row':<8} {'Pruned in N Layers':<20} {'Layers'}")
    for row, count in top_pruned:
        layers_list = [l for l, s in all_row_status.items() if s.get(row) == "pruned"]
        print(f"   {row:<8} {count:<20} {layers_list[:10]}" + ("..." if len(layers_list) > 10 else ""))
    
    # Top 20 most frequently kept rows
    top_kept = sorted(row_kept_count.items(), key=lambda x: x[1], reverse=True)[:20]
    print(f"\n📈 Top 20 Most Frequently KEPT rows:")
    print(f"   {'Row':<8} {'Kept in N Layers':<20} {'Layers'}")
    for row, count in top_kept:
        layers_list = [l for l, s in all_row_status.items() if s.get(row) == "kept"]
        print(f"   {row:<8} {count:<20} {layers_list[:10]}" + ("..." if len(layers_list) > 10 else ""))
    
    # ==================== VISUALIZATIONS ====================
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Heatmap: Row x Layer (pruned/kept/mixed)
    ax = fig.add_subplot(gs[0, :])
    
    # Create matrix: rows x layers
    status_matrix = np.zeros((2048, len(all_masks)))
    for col_idx, layer_id in enumerate(sorted(all_masks.keys())):
        for row_idx in range(2048):
            state = all_row_status[layer_id].get(row_idx, "mixed")
            if state == "pruned":
                status_matrix[row_idx, col_idx] = -1
            elif state == "kept":
                status_matrix[row_idx, col_idx] = 1
            else:
                status_matrix[row_idx, col_idx] = 0
    
    # Downsample for visibility
    step = 8
    status_display = status_matrix[::step, :]
    
    im = ax.imshow(status_display, aspect='auto', cmap='RdYlGn', 
                   vmin=-1, vmax=1, interpolation='nearest')
    ax.set_xlabel('Layer', fontweight='bold', fontsize=12)
    ax.set_ylabel('Row Index (downsampled)', fontweight='bold', fontsize=12)
    ax.set_title('Row Status Across All Layers\n(Red=Pruned, Yellow=Mixed, Green=Kept)', 
                fontweight='bold', fontsize=14)
    plt.colorbar(im, ax=ax, label='Status')
    
    # 2. Histogram: Pruning frequency per row
    ax = fig.add_subplot(gs[1, 0])
    
    pruned_counts = [row_pruned_count[r] for r in range(2048)]
    ax.hist(pruned_counts, bins=50, alpha=0.7, color='red', edgecolor='black')
    ax.set_xlabel('# Layers Pruning This Row', fontweight='bold')
    ax.set_ylabel('# Rows', fontweight='bold')
    ax.set_title('Distribution: How Often Each Row Is Pruned', fontweight='bold')
    ax.grid(alpha=0.3)
    
    # 3. Histogram: Kept frequency per row
    ax = fig.add_subplot(gs[1, 1])
    
    kept_counts = [row_kept_count[r] for r in range(2048)]
    ax.hist(kept_counts, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax.set_xlabel('# Layers Keeping This Row', fontweight='bold')
    ax.set_ylabel('# Rows', fontweight='bold')
    ax.set_title('Distribution: How Often Each Row Is Kept', fontweight='bold')
    ax.grid(alpha=0.3)
    
    # 4. Position bias
    ax = fig.add_subplot(gs[1, 2])
    
    positions = list(range(2048))
    colors = ['red' if row_pruned_count[r] > num_layers * 0.5 else 
              'green' if row_kept_count[r] > num_layers * 0.5 else 'gray'
              for r in positions]
    
    ax.scatter(positions, pruned_counts, c=colors, alpha=0.3, s=1)
    ax.set_xlabel('Row Index', fontweight='bold')
    ax.set_ylabel('# Layers Pruning This Row', fontweight='bold')
    ax.set_title('Position Bias in State Space', fontweight='bold')
    ax.grid(alpha=0.3)
    
    # 5. Layer structure evolution
    ax = fig.add_subplot(gs[2, 0])
    
    df_stats = pd.DataFrame(layer_stats)
    ax.plot(df_stats['layer'], df_stats['fully_pruned'], 'o-', label='Fully Pruned', linewidth=2)
    ax.plot(df_stats['layer'], df_stats['fully_kept'], 's-', label='Fully Kept', linewidth=2)
    ax.plot(df_stats['layer'], df_stats['mixed'], '^-', label='Mixed', linewidth=2)
    ax.set_xlabel('Layer', fontweight='bold')
    ax.set_ylabel('Number of Rows', fontweight='bold')
    ax.set_title('Row Status Evolution Across Layers', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 6. Structured percentage by layer
    ax = fig.add_subplot(gs[2, 1])
    
    ax.bar(df_stats['layer'], df_stats['structured_pct'], alpha=0.7, 
           color='steelblue', edgecolor='black')
    ax.axhline(50, color='red', linestyle='--', linewidth=2, label='50% threshold')
    ax.set_xlabel('Layer', fontweight='bold')
    ax.set_ylabel('Structured %', fontweight='bold')
    ax.set_title('Structured Sparsity % Per Layer', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 7. Volatility scatter
    ax = fig.add_subplot(gs[2, 2])
    
    if len(volatile_rows) > 0:
        volatile_arr = np.array(volatile_rows)
        ax.scatter(volatile_arr[:, 1], volatile_arr[:, 2], 
                  alpha=0.5, s=50, c=volatile_arr[:, 0], cmap='viridis')
        ax.set_xlabel('# Layers Pruned', fontweight='bold')
        ax.set_ylabel('# Layers Kept', fontweight='bold')
        ax.set_title('Volatile Rows: Pruned vs Kept', fontweight='bold')
        ax.plot([0, num_layers], [0, num_layers], 'r--', alpha=0.5, label='Equal')
        ax.legend()
    else:
        ax.text(0.5, 0.5, 'No volatile rows found', 
               ha='center', va='center', transform=ax.transAxes)
    ax.grid(alpha=0.3)
    
    output_path = os.path.join(run_dir, 'cross_layer_patterns.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved visualization: {output_path}")
    
    # ==================== SAVE DETAILED DATA ====================
    
    # Save row frequency data
    row_freq_data = []
    for row_idx in range(2048):
        row_freq_data.append({
            'row': row_idx,
            'pruned_count': row_pruned_count[row_idx],
            'kept_count': row_kept_count[row_idx],
            'mixed_count': row_mixed_count[row_idx],
            'universal_pruned': row_idx in universal_pruned,
            'universal_kept': row_idx in universal_kept,
            'mostly_pruned': row_idx in mostly_pruned,
            'mostly_kept': row_idx in mostly_kept
        })
    
    df_freq = pd.DataFrame(row_freq_data)
    freq_path = os.path.join(run_dir, 'row_frequency_across_layers.csv')
    df_freq.to_csv(freq_path, index=False)
    print(f"✓ Saved row frequency data: {freq_path}")
    
    # Save layer structure data
    struct_path = os.path.join(run_dir, 'layer_structure_summary.csv')
    df_stats.to_csv(struct_path, index=False)
    print(f"✓ Saved layer structure data: {struct_path}")
    
    # Save universal patterns
    universal_path = os.path.join(run_dir, 'universal_patterns.json')
    with open(universal_path, 'w') as f:
        json.dump({
            'universal_pruned_rows': universal_pruned,
            'universal_kept_rows': universal_kept,
            'mostly_pruned_rows': mostly_pruned,
            'mostly_kept_rows': mostly_kept,
            'num_layers_analyzed': num_layers
        }, f, indent=2)
    print(f"✓ Saved universal patterns: {universal_path}")
    
    # ==================== SUMMARY STATISTICS ====================
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    print(f"\n📊 Overall Pattern:")
    print(f"   Total rows: 2048")
    print(f"   Universal pruned (all {num_layers} layers): {len(universal_pruned)} ({len(universal_pruned)/2048*100:.1f}%)")
    print(f"   Universal kept (all {num_layers} layers): {len(universal_kept)} ({len(universal_kept)/2048*100:.1f}%)")
    print(f"   Mostly pruned (>75% layers): {len(mostly_pruned)} ({len(mostly_pruned)/2048*100:.1f}%)")
    print(f"   Mostly kept (>75% layers): {len(mostly_kept)} ({len(mostly_kept)/2048*100:.1f}%)")
    print(f"   Volatile (both pruned & kept): {len(volatile_rows)} ({len(volatile_rows)/2048*100:.1f}%)")
    
    print(f"\n📊 Highly Structured Layers (>50% structured):")
    highly_structured = df_stats[df_stats['structured_pct'] > 50]
    if len(highly_structured) > 0:
        for _, row in highly_structured.iterrows():
            print(f"   Layer {int(row['layer']):2d}: {row['structured_pct']:.1f}%")
    else:
        print("   None found")
    
    return df_freq, df_stats, all_masks

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        exp_dir = f"./experiments/{sys.argv[1]}"
    else:
        exp_dir = "./experiments/m370m_ssm50_mask"
    
    print(f"Analyzing experiment: {exp_dir}\n")
    analyze_cross_layer_patterns(exp_dir)
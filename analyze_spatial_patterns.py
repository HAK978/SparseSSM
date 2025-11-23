"""
Analyze spatial patterns in FINAL pruning masks.
Shows structural redundancy in the final aggregated pruning decision.

Usage:
    python analyze_final_masks.py <overlap_dir>
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import pandas as pd
import argparse


def analyze_layer_final_mask(layer_dir, output_dir):
    """Load and analyze the final pruning mask for a layer."""
    mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
    
    if not os.path.exists(mask_path):
        print(f"  ❌ No final mask found")
        return None, None
    
    # Load mask (True = kept, False = pruned)
    mask = torch.load(mask_path)
    pruned = (~mask).float().numpy()  # 1=pruned, 0=kept
    
    rows, cols = pruned.shape
    total = rows * cols
    num_pruned = pruned.sum()
    sparsity = num_pruned / total
    
    print(f"  Shape: ({rows}, {cols}), Pruned: {int(num_pruned)}/{total} ({sparsity*100:.1f}%)")
    
    # Row/Column statistics
    rows_fully_pruned = (pruned.sum(axis=1) == cols).sum()
    rows_fully_kept = (pruned.sum(axis=1) == 0).sum()
    cols_fully_pruned = (pruned.sum(axis=0) == rows).sum()
    cols_fully_kept = (pruned.sum(axis=0) == 0).sum()
    
    # Sparsity distribution
    row_sparsity = pruned.mean(axis=1)
    col_sparsity = pruned.mean(axis=0)
    
    stats = {
        "layer": os.path.basename(layer_dir),
        "rows": rows,
        "cols": cols,
        "total_elements": total,
        "num_pruned": int(num_pruned),
        "sparsity_pct": sparsity * 100,
        "rows_fully_pruned": int(rows_fully_pruned),
        "rows_fully_kept": int(rows_fully_kept),
        "cols_fully_pruned": int(cols_fully_pruned),
        "cols_fully_kept": int(cols_fully_kept),
        "mean_row_sparsity": row_sparsity.mean() * 100,
        "std_row_sparsity": row_sparsity.std() * 100,
        "mean_col_sparsity": col_sparsity.mean() * 100,
        "std_col_sparsity": col_sparsity.std() * 100,
    }
    
    print(f"  Rows: {rows_fully_pruned} fully pruned, {rows_fully_kept} fully kept")
    print(f"  Cols: {cols_fully_pruned} fully pruned, {cols_fully_kept} fully kept")
    
    # Visualize
    layer_name = os.path.basename(layer_dir)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Heatmap
    im = axes[0, 0].imshow(pruned, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[0, 0], label='Pruned (1) vs Kept (0)')
    axes[0, 0].set_title(f'{layer_name} - Final Pruning Mask')
    axes[0, 0].set_xlabel('N (state dim)')
    axes[0, 0].set_ylabel('D (model dim)')
    
    # 2. Row sparsity
    axes[0, 1].plot(row_sparsity * 100, alpha=0.7)
    axes[0, 1].axhline(sparsity*100, color='red', linestyle='--', label=f'Overall {sparsity*100:.1f}%')
    axes[0, 1].set_xlabel('Row index')
    axes[0, 1].set_ylabel('Sparsity (%)')
    axes[0, 1].set_title(f'{layer_name} - Row-wise Sparsity')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Column sparsity
    axes[1, 0].plot(col_sparsity * 100, alpha=0.7, color='orange')
    axes[1, 0].axhline(sparsity*100, color='red', linestyle='--', label=f'Overall {sparsity*100:.1f}%')
    axes[1, 0].set_xlabel('Column index')
    axes[1, 0].set_ylabel('Sparsity (%)')
    axes[1, 0].set_title(f'{layer_name} - Column-wise Sparsity')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Distribution
    axes[1, 1].hist(row_sparsity * 100, bins=30, alpha=0.5, label='Row distribution', edgecolor='black')
    axes[1, 1].hist(col_sparsity * 100, bins=30, alpha=0.5, label='Col distribution', edgecolor='black')
    axes[1, 1].axvline(sparsity*100, color='red', linestyle='--', linewidth=2, label=f'Target {sparsity*100:.1f}%')
    axes[1, 1].set_xlabel('Sparsity (%)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title(f'{layer_name} - Sparsity Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{layer_name}_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {output_path}")
    
    return pruned, stats


def main(overlap_dir):
    print(f"\n{'='*70}")
    print(f"FINAL MASK SPATIAL ANALYSIS")
    print(f"{'='*70}\n")
    print(f"Analyzing: {overlap_dir}\n")
    
    output_dir = os.path.join(os.path.dirname(overlap_dir), "final_mask_analysis")
    os.makedirs(output_dir, exist_ok=True)
    
    layer_dirs = sorted(glob.glob(os.path.join(overlap_dir, "layer*")))
    
    if not layer_dirs:
        print(f"❌ No layer directories found")
        return
    
    print(f"Found {len(layer_dirs)} layers\n{'='*70}\n")
    
    all_stats = []
    
    for layer_dir in layer_dirs:
        print(f"Processing {os.path.basename(layer_dir)}...")
        pruned, stats = analyze_layer_final_mask(layer_dir, output_dir)
        
        if stats is None:
            print(f"  ⚠️  Skipping\n")
            continue
            
        all_stats.append(stats)
        print()
    
    if all_stats:
        df = pd.DataFrame(all_stats)
        summary_path = os.path.join(output_dir, "final_mask_summary.csv")
        df.to_csv(summary_path, index=False)
        
        print(f"\n{'='*70}")
        print(f"SUMMARY ACROSS ALL LAYERS")
        print(f"{'='*70}\n")
        print(df[['layer', 'sparsity_pct', 'rows_fully_pruned', 'cols_fully_pruned', 
                  'std_row_sparsity', 'std_col_sparsity']].to_string(index=False))
        print(f"\n💾 Saved: {summary_path}")
        
        # Interpretation
        print(f"\n{'='*70}")
        print("INTERPRETATION - Answering Your Professor's Question:")
        print(f"{'='*70}\n")
        
        avg_rows_full = df['rows_fully_pruned'].mean()
        avg_cols_full = df['cols_fully_pruned'].mean()
        avg_std_row = df['std_row_sparsity'].mean()
        avg_std_col = df['std_col_sparsity'].mean()
        
        print(f"📊 Structure Indicators:")
        print(f"   • Avg rows fully pruned: {avg_rows_full:.1f} per layer")
        print(f"   • Avg cols fully pruned: {avg_cols_full:.1f} per layer")
        print(f"   • Avg row std: {avg_std_row:.1f}%")
        print(f"   • Avg col std: {avg_std_col:.1f}%\n")
        
        if avg_rows_full > 50 or avg_cols_full > 5:
            print("✅ ANSWER: YES, there IS structural pattern!")
            print("   • Many rows/columns are fully pruned")
            print("   • Pruning targets specific structural components")
            print("   • Not just random numerical overlap")
            print("\n   Your professor's diagram: This is the LEFT case")
            print("   (pruned weights form blocks/stripes, not scattered)")
        elif avg_std_row > 20 or avg_std_col > 20:
            print("⚠️  ANSWER: MIXED - some structure, high variation")
            print("   • Sparsity varies significantly across rows/cols")
            print("   • Some structural tendency, but not consistent")
            print("\n   Your professor's diagram: Between left and right")
        else:
            print("❌ ANSWER: NO, pruning is distributed/random")
            print("   • Few fully pruned rows/columns")
            print("   • Uniform sparsity distribution")
            print("   • High overlap is purely numerical")
            print("\n   Your professor's diagram: This is the RIGHT case")
            print("   (pruned weights scattered randomly)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze final pruning mask spatial patterns")
    parser.add_argument("overlap_dir", type=str, help="Path to overlap directory")
    args = parser.parse_args()
    
    if not os.path.exists(args.overlap_dir):
        print(f"❌ Directory not found: {args.overlap_dir}")
        exit(1)
    
    main(args.overlap_dir)
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from scipy.stats import spearmanr, pearsonr
from collections import defaultdict

def compare_early_vs_late_layers(experiment_dir):
    """
    Compare pruning patterns between volatile early layers and stable late layers:
    - Do early layers' volatile decisions relate to late layers' stable decisions?
    - Can we predict late-layer masks from early-layer masks?
    - How does information flow through the network affect pruning?
    """
    
    # Find experiment directory
    run_dirs = glob.glob(os.path.join(experiment_dir, "20*"))
    if not run_dirs:
        print(f"No run directories found in {experiment_dir}")
        return
    
    run_dir = sorted(run_dirs)[-1]
    overlap_dir = os.path.join(run_dir, "overlap")
    
    print("=" * 80)
    print("EARLY vs LATE LAYER COMPARISON ANALYSIS")
    print("=" * 80)
    print(f"Analyzing: {overlap_dir}\n")
    
    # Define layer groups based on Jaccard stability
    early_layers = list(range(0, 12))      # Volatile (Jaccard 0.71-0.88)
    mid_layers = list(range(12, 24))       # Transitioning
    late_layers = list(range(24, 48))      # Stable (Jaccard 0.86-0.996)
    
    # Highly structured layers for special analysis
    structured_layers = [31, 34]
    
    print(f"Layer Groups:")
    print(f"  Early (volatile):    {early_layers}")
    print(f"  Mid (transitioning): {mid_layers}")
    print(f"  Late (stable):       {late_layers}")
    print(f"  Highly structured:   {structured_layers}\n")
    
    # Load all masks
    all_masks = {}
    all_row_status = {}
    
    for layer_id in range(48):
        layer_dir = os.path.join(overlap_dir, f"layer{layer_id:02d}")
        mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
        
        if not os.path.exists(mask_path):
            continue
        
        mask = torch.load(mask_path, weights_only=True)
        mask_np = mask.numpy().astype(float)
        all_masks[layer_id] = mask_np
        
        # Row status: -1=pruned, 0=mixed, 1=kept
        row_density = mask_np.mean(axis=1)
        status = np.zeros(len(row_density))
        status[row_density == 0.0] = -1
        status[row_density == 1.0] = 1
        all_row_status[layer_id] = status
    
    print(f"✓ Loaded {len(all_masks)} layer masks\n")
    
    # ==================== ANALYSIS 1: Row-Level Correlation ====================
    print("=" * 80)
    print("ANALYSIS 1: ROW STATUS CORRELATION (Early vs Late)")
    print("=" * 80)
    
    # Compare each early layer with each late layer
    correlation_matrix = np.zeros((len(early_layers), len(late_layers)))
    
    for i, early_id in enumerate(early_layers):
        for j, late_id in enumerate(late_layers):
            if early_id in all_row_status and late_id in all_row_status:
                early_status = all_row_status[early_id]
                late_status = all_row_status[late_id]
                
                # Spearman correlation (non-parametric, handles ordinal data well)
                corr, _ = spearmanr(early_status, late_status)
                correlation_matrix[i, j] = corr
    
    print(f"\nCorrelation Matrix (Spearman):")
    print(f"Rows = Early Layers (0-11), Cols = Late Layers (24-47)")
    print(f"Values close to +1 = strong positive correlation (same pruning decisions)")
    print(f"Values close to 0  = no correlation (independent decisions)")
    print(f"Values close to -1 = negative correlation (opposite decisions)\n")
    
    # Show average correlations
    avg_corr_per_early = correlation_matrix.mean(axis=1)
    avg_corr_per_late = correlation_matrix.mean(axis=0)
    
    print("Average correlation with late layers:")
    for i, layer_id in enumerate(early_layers):
        print(f"  Layer {layer_id:2d}: {avg_corr_per_early[i]:.3f}")
    
    # ==================== ANALYSIS 2: Dimension Fate Tracking ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 2: DIMENSION FATE - Following Rows Through the Network")
    print("=" * 80)
    
    # Track what happens to rows that are pruned/kept in Layer 0
    layer0_status = all_row_status[0]
    layer31_status = all_row_status[31]
    
    # Categorize Layer 0 rows
    layer0_pruned = np.where(layer0_status == -1)[0]
    layer0_kept = np.where(layer0_status == 1)[0]
    layer0_mixed = np.where(layer0_status == 0)[0]
    
    print(f"\nLayer 0 → Layer 31 Transitions:")
    print(f"\n1. Rows FULLY PRUNED in Layer 0 ({len(layer0_pruned)} rows):")
    
    fate_pruned = {
        'stay_pruned': 0,
        'become_mixed': 0,
        'become_kept': 0
    }
    
    for row in layer0_pruned:
        if layer31_status[row] == -1:
            fate_pruned['stay_pruned'] += 1
        elif layer31_status[row] == 0:
            fate_pruned['become_mixed'] += 1
        else:
            fate_pruned['become_kept'] += 1
    
    print(f"   Stay pruned in Layer 31:  {fate_pruned['stay_pruned']:4d} ({fate_pruned['stay_pruned']/len(layer0_pruned)*100:5.1f}%)")
    print(f"   Become mixed in Layer 31: {fate_pruned['become_mixed']:4d} ({fate_pruned['become_mixed']/len(layer0_pruned)*100:5.1f}%)")
    print(f"   Become kept in Layer 31:  {fate_pruned['become_kept']:4d} ({fate_pruned['become_kept']/len(layer0_pruned)*100:5.1f}%)")
    
    print(f"\n2. Rows FULLY KEPT in Layer 0 ({len(layer0_kept)} rows):")
    
    fate_kept = {
        'stay_kept': 0,
        'become_mixed': 0,
        'become_pruned': 0
    }
    
    for row in layer0_kept:
        if layer31_status[row] == 1:
            fate_kept['stay_kept'] += 1
        elif layer31_status[row] == 0:
            fate_kept['become_mixed'] += 1
        else:
            fate_kept['become_pruned'] += 1
    
    print(f"   Stay kept in Layer 31:    {fate_kept['stay_kept']:4d} ({fate_kept['stay_kept']/len(layer0_kept)*100:5.1f}%)")
    print(f"   Become mixed in Layer 31: {fate_kept['become_mixed']:4d} ({fate_kept['become_mixed']/len(layer0_kept)*100:5.1f}%)")
    print(f"   Become pruned in Layer 31:{fate_kept['become_pruned']:4d} ({fate_kept['become_pruned']/len(layer0_kept)*100:5.1f}%)")
    
    print(f"\n3. Rows MIXED in Layer 0 ({len(layer0_mixed)} rows):")
    
    fate_mixed = {
        'become_pruned': 0,
        'stay_mixed': 0,
        'become_kept': 0
    }
    
    for row in layer0_mixed:
        if layer31_status[row] == -1:
            fate_mixed['become_pruned'] += 1
        elif layer31_status[row] == 0:
            fate_mixed['stay_mixed'] += 1
        else:
            fate_mixed['become_kept'] += 1
    
    print(f"   Become pruned in Layer 31: {fate_mixed['become_pruned']:4d} ({fate_mixed['become_pruned']/len(layer0_mixed)*100:5.1f}%)")
    print(f"   Stay mixed in Layer 31:    {fate_mixed['stay_mixed']:4d} ({fate_mixed['stay_mixed']/len(layer0_mixed)*100:5.1f}%)")
    print(f"   Become kept in Layer 31:   {fate_mixed['become_kept']:4d} ({fate_mixed['become_kept']/len(layer0_mixed)*100:5.1f}%)")
    
    # ==================== ANALYSIS 3: Agreement Analysis ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 3: LAYER AGREEMENT - Do Early and Late Layers Agree?")
    print("=" * 80)
    
    # Calculate agreement between Layer 0 and Layer 31
    agreement = (layer0_status == layer31_status).mean()
    
    print(f"\nLayer 0 vs Layer 31 Agreement: {agreement:.3f} ({agreement*100:.1f}%)")
    
    # Agreement for specific categories
    both_pruned = ((layer0_status == -1) & (layer31_status == -1)).sum()
    both_kept = ((layer0_status == 1) & (layer31_status == 1)).sum()
    both_mixed = ((layer0_status == 0) & (layer31_status == 0)).sum()
    
    print(f"  Both fully pruned:  {both_pruned:4d} rows")
    print(f"  Both fully kept:    {both_kept:4d} rows")
    print(f"  Both mixed:         {both_mixed:4d} rows")
    print(f"  Total agreement:    {both_pruned + both_kept + both_mixed:4d} rows ({(both_pruned + both_kept + both_mixed)/2048*100:.1f}%)")
    
    # Disagreement patterns
    print(f"\nDisagreement Patterns:")
    l0_pruned_l31_kept = ((layer0_status == -1) & (layer31_status == 1)).sum()
    l0_kept_l31_pruned = ((layer0_status == 1) & (layer31_status == -1)).sum()
    
    print(f"  Layer 0 pruned but Layer 31 kept:  {l0_pruned_l31_kept:4d} rows")
    print(f"  Layer 0 kept but Layer 31 pruned:  {l0_kept_l31_pruned:4d} rows")
    
    # ==================== ANALYSIS 4: Convergence Point ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 4: CONVERGENCE - At Which Layer Does Pruning Stabilize?")
    print("=" * 80)
    
    # Calculate agreement with Layer 31 for each layer
    convergence_scores = []
    
    for layer_id in sorted(all_row_status.keys()):
        status = all_row_status[layer_id]
        agreement_with_31 = (status == layer31_status).mean()
        convergence_scores.append({
            'layer': layer_id,
            'agreement_with_layer31': agreement_with_31
        })
    
    df_convergence = pd.DataFrame(convergence_scores)
    
    print(f"\nAgreement with Layer 31 (target stable layer):")
    
    # Show every 5th layer
    for i in range(0, 48, 5):
        if i in df_convergence['layer'].values:
            row = df_convergence[df_convergence['layer'] == i].iloc[0]
            print(f"  Layer {int(row['layer']):2d}: {row['agreement_with_layer31']:.3f} ({row['agreement_with_layer31']*100:.1f}%)")
    
    # Find convergence point (when agreement > 0.8)
    convergence_layer = df_convergence[df_convergence['agreement_with_layer31'] > 0.8]['layer'].min()
    print(f"\n→ Convergence point: Layer {int(convergence_layer)} (agreement > 80%)")
    
    # ==================== ANALYSIS 5: Predictive Power ====================
    print("\n" + "=" * 80)
    print("ANALYSIS 5: PREDICTIVE POWER - Can Early Layers Predict Late Pruning?")
    print("=" * 80)
    
    # Can we predict Layer 31's structured rows from Layer 0?
    layer31_pruned = np.where(layer31_status == -1)[0]
    layer31_kept = np.where(layer31_status == 1)[0]
    
    # What fraction of Layer 31's pruned rows were already pruned in Layer 0?
    predicted_pruned = np.isin(layer31_pruned, layer0_pruned).sum()
    print(f"\nLayer 31's {len(layer31_pruned)} fully pruned rows:")
    print(f"  Already fully pruned in Layer 0: {predicted_pruned} ({predicted_pruned/len(layer31_pruned)*100:.1f}%)")
    
    # What fraction of Layer 31's kept rows were already kept in Layer 0?
    predicted_kept = np.isin(layer31_kept, layer0_kept).sum()
    print(f"\nLayer 31's {len(layer31_kept)} fully kept rows:")
    print(f"  Already fully kept in Layer 0: {predicted_kept} ({predicted_kept/len(layer31_kept)*100:.1f}%)")
    
    # ==================== VISUALIZATIONS ====================
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Correlation heatmap
    ax = axes[0, 0]
    im = ax.imshow(correlation_matrix, aspect='auto', cmap='RdYlGn', vmin=-1, vmax=1)
    ax.set_xlabel('Late Layers (24-47)', fontweight='bold')
    ax.set_ylabel('Early Layers (0-11)', fontweight='bold')
    ax.set_title('Correlation: Early vs Late Layer Pruning', fontweight='bold')
    ax.set_xticks(range(0, len(late_layers), 4))
    ax.set_xticklabels([late_layers[i] for i in range(0, len(late_layers), 4)])
    ax.set_yticks(range(len(early_layers)))
    ax.set_yticklabels(early_layers)
    plt.colorbar(im, ax=ax, label='Spearman Correlation')
    
    # 2. Convergence plot
    ax = axes[0, 1]
    ax.plot(df_convergence['layer'], df_convergence['agreement_with_layer31'], 
            'o-', linewidth=2, markersize=6, color='steelblue')
    ax.axhline(0.8, color='red', linestyle='--', linewidth=2, label='80% threshold')
    ax.axvline(convergence_layer, color='orange', linestyle='--', linewidth=2, 
              label=f'Convergence (L{int(convergence_layer)})')
    ax.set_xlabel('Layer', fontweight='bold')
    ax.set_ylabel('Agreement with Layer 31', fontweight='bold')
    ax.set_title('Convergence to Stable Pattern', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Sankey-style fate diagram
    ax = axes[0, 2]
    
    # Layer 0 pruned → Layer 31 fates
    categories = ['L0:\nPruned', 'L0:\nMixed', 'L0:\nKept']
    l31_pruned = [fate_pruned['stay_pruned'], fate_mixed['become_pruned'], fate_kept['become_pruned']]
    l31_mixed = [fate_pruned['become_mixed'], fate_mixed['stay_mixed'], fate_kept['become_mixed']]
    l31_kept = [fate_pruned['become_kept'], fate_mixed['become_kept'], fate_kept['stay_kept']]
    
    x = np.arange(len(categories))
    width = 0.25
    
    ax.bar(x - width, l31_pruned, width, label='L31: Pruned', color='red', alpha=0.7)
    ax.bar(x, l31_mixed, width, label='L31: Mixed', color='orange', alpha=0.7)
    ax.bar(x + width, l31_kept, width, label='L31: Kept', color='green', alpha=0.7)
    
    ax.set_xlabel('Layer 0 Status', fontweight='bold')
    ax.set_ylabel('Number of Rows', fontweight='bold')
    ax.set_title('Dimension Fate: Layer 0 → Layer 31', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    # 4. Agreement breakdown
    ax = axes[1, 0]
    
    agreement_cats = ['Both\nPruned', 'Both\nMixed', 'Both\nKept', 
                     'L0 Pruned\nL31 Kept', 'L0 Kept\nL31 Pruned']
    agreement_vals = [both_pruned, both_mixed, both_kept, 
                     l0_pruned_l31_kept, l0_kept_l31_pruned]
    colors = ['red', 'orange', 'green', 'yellow', 'purple']
    
    ax.bar(agreement_cats, agreement_vals, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Number of Rows', fontweight='bold')
    ax.set_title('Layer 0 vs Layer 31: Agreement Breakdown', fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    
    # 5. Row status through network
    ax = axes[1, 1]
    
    # Track a few example rows through all layers
    example_rows = [3, 16, 100, 500, 1000]  # Mix of different patterns
    
    for row in example_rows:
        trajectory = [all_row_status[l][row] for l in sorted(all_row_status.keys())]
        ax.plot(sorted(all_row_status.keys()), trajectory, 'o-', 
               label=f'Row {row}', linewidth=2, markersize=4)
    
    ax.axhline(-1, color='red', linestyle='--', alpha=0.3, label='Fully Pruned')
    ax.axhline(0, color='orange', linestyle='--', alpha=0.3, label='Mixed')
    ax.axhline(1, color='green', linestyle='--', alpha=0.3, label='Fully Kept')
    ax.set_xlabel('Layer', fontweight='bold')
    ax.set_ylabel('Row Status', fontweight='bold')
    ax.set_title('Example Row Trajectories Through Network', fontweight='bold')
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(['Pruned', 'Mixed', 'Kept'])
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)
    
    # 6. Predictive accuracy
    ax = axes[1, 2]
    
    prediction_accuracy = [
        ('L31 Pruned\nfrom L0', predicted_pruned / len(layer31_pruned) * 100),
        ('L31 Kept\nfrom L0', predicted_kept / len(layer31_kept) * 100)
    ]
    
    labels, values = zip(*prediction_accuracy)
    bars = ax.bar(labels, values, color=['red', 'green'], alpha=0.7, edgecolor='black')
    ax.axhline(50, color='black', linestyle='--', linewidth=2, label='Random guess (50%)')
    ax.set_ylabel('Prediction Accuracy (%)', fontweight='bold')
    ax.set_title('Can Layer 0 Predict Layer 31?', fontweight='bold')
    ax.set_ylim([0, 100])
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    output_path = os.path.join(run_dir, 'early_vs_late_layer_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved visualization: {output_path}")
    
    # Save detailed results
    results = {
        'correlation_matrix': correlation_matrix.tolist(),
        'convergence_layer': int(convergence_layer),
        'layer0_to_layer31': {
            'pruned_fate': fate_pruned,
            'kept_fate': fate_kept,
            'mixed_fate': fate_mixed
        },
        'agreement': {
            'total': float(agreement),
            'both_pruned': int(both_pruned),
            'both_kept': int(both_kept),
            'both_mixed': int(both_mixed)
        },
        'predictive_power': {
            'l31_pruned_predicted': f"{predicted_pruned}/{len(layer31_pruned)} ({predicted_pruned/len(layer31_pruned)*100:.1f}%)",
            'l31_kept_predicted': f"{predicted_kept}/{len(layer31_kept)} ({predicted_kept/len(layer31_kept)*100:.1f}%)"
        }
    }
    
    import json
    results_path = os.path.join(run_dir, 'early_vs_late_analysis.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved results: {results_path}")
    
    df_convergence.to_csv(os.path.join(run_dir, 'layer_convergence.csv'), index=False)
    print(f"✓ Saved convergence data: layer_convergence.csv")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    
    return results

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        exp_dir = f"./experiments/{sys.argv[1]}"
    else:
        exp_dir = "./experiments/m370m_ssm50_mask"
    
    print(f"Analyzing experiment: {exp_dir}\n")
    compare_early_vs_late_layers(exp_dir)
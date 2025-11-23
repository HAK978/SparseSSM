import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import glob
import os

def correlate_stability_with_overlap(first_stable_dir, overlap_dir):
    """
    Correlate first-stable results with original overlap analysis
    to understand why some layers need more timesteps to stabilize
    """
    
    print("=" * 80)
    print("CORRELATING FIRST-STABLE WITH OVERLAP ANALYSIS")
    print("=" * 80)
    
    # Load first-stable data
    stability_dir = os.path.join(first_stable_dir, "stability")
    stable_timesteps = []
    stable_jaccards = []
    
    for layer_id in range(48):
        filepath = os.path.join(stability_dir, f"stability_layer_{layer_id}.json")
        if os.path.exists(filepath):
            with open(filepath) as f:
                data = json.load(f)
                stable_timesteps.append(data['stable_timestep'])
                stable_jaccards.append(data['final_jaccard'])
        else:
            stable_timesteps.append(None)
            stable_jaccards.append(None)
    
    # Load overlap analysis data
    overlap_summary = os.path.join(overlap_dir, "layer_summary.csv")
    
    if not os.path.exists(overlap_summary):
        print(f"❌ Overlap summary not found: {overlap_summary}")
        print("   This file should have been created during the voting experiment")
        return
    
    df_overlap = pd.read_csv(overlap_summary)
    
    # Merge data
    df = pd.DataFrame({
        'layer': range(48),
        'stable_timestep': stable_timesteps,
        'stable_jaccard': stable_jaccards
    })
    
    # Add overlap metrics
    if 'mean' in df_overlap.columns:
        df['overlap_mean'] = df_overlap['mean'].values
        df['overlap_std'] = df_overlap['std'].values
        df['overlap_min'] = df_overlap['min'].values
        df['overlap_max'] = df_overlap['max'].values
    
    # Calculate correlations
    print("\n📊 CORRELATION ANALYSIS")
    print("-" * 80)
    
    if 'overlap_mean' in df.columns:
        corr_mean = df[['stable_timestep', 'overlap_mean']].corr().iloc[0, 1]
        corr_std = df[['stable_timestep', 'overlap_std']].corr().iloc[0, 1]
        corr_min = df[['stable_timestep', 'overlap_min']].corr().iloc[0, 1]
        
        print(f"Correlation: stable_timestep vs overlap_mean: {corr_mean:+.3f}")
        print(f"Correlation: stable_timestep vs overlap_std:  {corr_std:+.3f}")
        print(f"Correlation: stable_timestep vs overlap_min:  {corr_min:+.3f}")
        
        if corr_mean < -0.5:
            print("\n✓ STRONG NEGATIVE CORRELATION with overlap_mean!")
            print("  → Layers with LOW average Jaccard (volatile) take MORE timesteps")
        elif corr_mean > 0.5:
            print("\n⚠️  POSITIVE CORRELATION with overlap_mean!")
            print("  → Unexpected: high Jaccard layers taking MORE timesteps")
        else:
            print("\n⚠️  WEAK CORRELATION with overlap_mean")
    
    # Identify outliers
    print("\n🔍 OUTLIER ANALYSIS")
    print("-" * 80)
    
    # Layers that take long despite high overlap
    if 'overlap_mean' in df.columns:
        long_stable = df[df['stable_timestep'] > 500]
        if len(long_stable) > 0:
            print(f"\nLayers taking >500 timesteps to stabilize:")
            for _, row in long_stable.iterrows():
                layer = int(row['layer'])
                stable_t = int(row['stable_timestep'])
                overlap_m = row['overlap_mean']
                print(f"  Layer {layer:2d}: {stable_t:4d} timesteps, overlap_mean={overlap_m:.3f}")
        
        # Layers that stabilize quickly despite low overlap
        quick_stable = df[df['stable_timestep'] < 10]
        if len(quick_stable) > 0:
            print(f"\nLayers stabilizing in <10 timesteps:")
            for _, row in quick_stable.iterrows():
                layer = int(row['layer'])
                stable_t = int(row['stable_timestep'])
                overlap_m = row['overlap_mean']
                print(f"  Layer {layer:2d}: {stable_t:4d} timesteps, overlap_mean={overlap_m:.3f}")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    if 'overlap_mean' in df.columns:
        # 1. Scatter: Stable timestep vs Overlap mean
        ax = axes[0, 0]
        scatter = ax.scatter(df['overlap_mean'], df['stable_timestep'], 
                           s=100, alpha=0.6, c=df['layer'], cmap='viridis',
                           edgecolors='black')
        ax.set_xlabel('Overlap Mean Jaccard (Volatility)', fontweight='bold', fontsize=12)
        ax.set_ylabel('Stable Timestep', fontweight='bold', fontsize=12)
        ax.set_title('Correlation: Overlap vs First-Stable', fontweight='bold', fontsize=14)
        ax.grid(alpha=0.3)
        
        # Add regression line
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            df['overlap_mean'].dropna(), 
            df['stable_timestep'].dropna()
        )
        line_x = np.array([df['overlap_mean'].min(), df['overlap_mean'].max()])
        line_y = slope * line_x + intercept
        ax.plot(line_x, line_y, 'r--', linewidth=2, 
               label=f'r={r_value:.3f}, p={p_value:.4f}')
        ax.legend()
        plt.colorbar(scatter, ax=ax, label='Layer')
        
        # Annotate outliers
        for idx, row in df.iterrows():
            if row['stable_timestep'] > 700 or (row['stable_timestep'] < 10 and row['overlap_mean'] < 0.80):
                ax.annotate(f"L{int(row['layer'])}", 
                          xy=(row['overlap_mean'], row['stable_timestep']),
                          xytext=(5, 5), textcoords='offset points',
                          fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
        
        # 2. Overlap Mean vs Stable Timestep (both as lines)
        ax = axes[0, 1]
        ax2 = ax.twinx()
        
        line1 = ax.plot(df['layer'], df['overlap_mean'], 'o-', color='blue', 
                       linewidth=2, markersize=6, label='Overlap Mean')
        ax.set_xlabel('Layer', fontweight='bold', fontsize=12)
        ax.set_ylabel('Overlap Mean Jaccard', color='blue', fontweight='bold', fontsize=12)
        ax.tick_params(axis='y', labelcolor='blue')
        ax.grid(alpha=0.3)
        
        line2 = ax2.plot(df['layer'], df['stable_timestep'], 's-', color='red', 
                        linewidth=2, markersize=6, label='Stable Timestep')
        ax2.set_ylabel('Stable Timestep', color='red', fontweight='bold', fontsize=12)
        ax2.tick_params(axis='y', labelcolor='red')
        
        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper left')
        ax.set_title('Overlap vs Stability Over Layers', fontweight='bold', fontsize=14)
        
        # 3. Overlap Std vs Stable Timestep
        ax = axes[1, 0]
        ax.scatter(df['overlap_std'], df['stable_timestep'], 
                  s=100, alpha=0.6, c=df['layer'], cmap='plasma',
                  edgecolors='black')
        ax.set_xlabel('Overlap Std (Volatility)', fontweight='bold', fontsize=12)
        ax.set_ylabel('Stable Timestep', fontweight='bold', fontsize=12)
        ax.set_title('Volatility vs Stabilization Time', fontweight='bold', fontsize=14)
        ax.grid(alpha=0.3)
        
        # 4. Category breakdown
        ax = axes[1, 1]
        
        # Categorize layers
        def categorize(row):
            if row['overlap_mean'] < 0.75:
                return 'High Volatility'
            elif row['overlap_mean'] < 0.85:
                return 'Moderate Volatility'
            else:
                return 'Low Volatility'
        
        df['volatility_category'] = df.apply(categorize, axis=1)
        
        category_stats = df.groupby('volatility_category')['stable_timestep'].agg(['mean', 'std', 'count'])
        
        categories = category_stats.index
        means = category_stats['mean']
        stds = category_stats['std']
        counts = category_stats['count']
        
        x_pos = np.arange(len(categories))
        bars = ax.bar(x_pos, means, yerr=stds, alpha=0.7, capsize=10,
                     color=['red', 'orange', 'green'], edgecolor='black')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(categories, fontweight='bold')
        ax.set_ylabel('Mean Stable Timestep', fontweight='bold', fontsize=12)
        ax.set_title('Stabilization Time by Volatility Category', fontweight='bold', fontsize=14)
        ax.grid(alpha=0.3)
        
        # Add count labels
        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'n={int(count)}',
                   ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    output_path = os.path.join(first_stable_dir, 'correlation_overlap_stability.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {output_path}")
    
    # Save merged dataframe
    csv_path = os.path.join(first_stable_dir, 'merged_overlap_stability.csv')
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved merged data: {csv_path}")
    
    return df

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 2:
        first_stable_dir = f"./experiments/{sys.argv[1]}"
        overlap_dir = f"./experiments/{sys.argv[2]}"
    else:
        first_stable_dir = "./experiments/first_stable_085"
        
        # Try to find the most recent overlap directory
        pattern = "./experiments/m370m_ssm50_mask/20*"
        overlap_runs = glob.glob(pattern)
        if overlap_runs:
            overlap_dir = sorted(overlap_runs)[-1] + "/overlap"
        else:
            overlap_dir = "./experiments/m370m_ssm50_mask/2025-10-14_01-09-26/overlap"
    
    print(f"First-stable dir: {first_stable_dir}")
    print(f"Overlap dir: {overlap_dir}\n")
    
    # Find the actual run directory
    first_stable_runs = glob.glob(os.path.join(first_stable_dir, "20*"))
    if first_stable_runs:
        first_stable_dir = sorted(first_stable_runs)[-1]
    
    correlate_stability_with_overlap(first_stable_dir, overlap_dir)
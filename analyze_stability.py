import json
import glob
import os
import matplotlib.pyplot as plt
import numpy as np

def analyze_stability_patterns(experiment_dir):
    """Analyze why different layers reach stability at different timesteps"""
    
    # Find the run directory
    run_dirs = glob.glob(os.path.join(experiment_dir, "20*"))
    if not run_dirs:
        print(f"No run directories found in {experiment_dir}")
        return
    
    run_dir = sorted(run_dirs)[-1]  # Most recent
    stability_dir = os.path.join(run_dir, "stability")
    
    if not os.path.exists(stability_dir):
        print(f"No stability directory found: {stability_dir}")
        return
    
    print(f"Analyzing: {run_dir}")
    print("=" * 80)
    
    # Load all stability files
    stability_data = []
    for layer_id in range(48):
        filepath = os.path.join(stability_dir, f"stability_layer_{layer_id}.json")
        if os.path.exists(filepath):
            with open(filepath) as f:
                data = json.load(f)
                stability_data.append(data)
        else:
            print(f"Warning: Missing {filepath}")
    
    if not stability_data:
        print("No stability data found!")
        return
    
    # Extract key metrics
    layers = [d['layer'] for d in stability_data]
    stable_timesteps = [d['stable_timestep'] for d in stability_data]
    stable_pcts = [d['stable_timestep_pct'] for d in stability_data]
    final_jaccards = [d['final_jaccard'] for d in stability_data]
    num_checks = [d['num_timesteps_checked'] for d in stability_data]
    
    # Calculate statistics
    mean_stable_t = np.mean(stable_timesteps)
    median_stable_t = np.median(stable_timesteps)
    std_stable_t = np.std(stable_timesteps)
    
    print("\n📊 OVERALL STATISTICS")
    print("-" * 80)
    print(f"Mean stable timestep: {mean_stable_t:.1f} ({np.mean(stable_pcts):.1f}%)")
    print(f"Median stable timestep: {median_stable_t:.1f} ({np.median(stable_pcts):.1f}%)")
    print(f"Std deviation: {std_stable_t:.1f}")
    print(f"Min: {min(stable_timesteps)} (Layer {stable_timesteps.index(min(stable_timesteps))})")
    print(f"Max: {max(stable_timesteps)} (Layer {stable_timesteps.index(max(stable_timesteps))})")
    
    # Identify early vs late stabilizers
    early_threshold = 100  # Stabilize in first 100 timesteps
    late_threshold = 500   # Take more than 500 timesteps
    
    early_layers = [i for i, t in enumerate(stable_timesteps) if t < early_threshold]
    late_layers = [i for i, t in enumerate(stable_timesteps) if t > late_threshold]
    
    print(f"\n🚀 EARLY STABILIZERS (<100 timesteps): {len(early_layers)} layers")
    print(f"   Layers: {early_layers[:20]}" + ("..." if len(early_layers) > 20 else ""))
    
    print(f"\n🐌 LATE STABILIZERS (>500 timesteps): {len(late_layers)} layers")
    for layer_id in late_layers:
        t = stable_timesteps[layer_id]
        pct = stable_pcts[layer_id]
        j = final_jaccards[layer_id]
        print(f"   Layer {layer_id:2d}: t={t:4d} ({pct:5.1f}%), final_jaccard={j:.4f}")
    
    # Look for patterns by position in network
    print("\n📍 PATTERN BY NETWORK POSITION")
    print("-" * 80)
    
    # Group by sections
    sections = {
        "Early (0-11)": stable_timesteps[0:12],
        "Early-Mid (12-23)": stable_timesteps[12:24],
        "Mid-Late (24-35)": stable_timesteps[24:36],
        "Late (36-47)": stable_timesteps[36:48]
    }
    
    for name, values in sections.items():
        print(f"{name:20s}: mean={np.mean(values):6.1f}, median={np.median(values):6.1f}, std={np.std(values):6.1f}")
    
    # Check for alternating pattern in early layers
    print("\n🔍 EARLY LAYER PATTERN (Layers 0-9)")
    print("-" * 80)
    for i in range(min(10, len(stable_timesteps))):
        t = stable_timesteps[i]
        category = "EARLY" if t < 100 else "LATE"
        print(f"Layer {i}: {t:4d} timesteps ({stable_pcts[i]:5.1f}%) [{category}]")
    
    # Look for alternating pattern
    early_layers_first10 = [i for i in range(10) if stable_timesteps[i] < 100]
    late_layers_first10 = [i for i in range(10) if stable_timesteps[i] >= 100]
    
    if early_layers_first10 and late_layers_first10:
        print(f"\n🎯 PATTERN DETECTED:")
        print(f"   Quick stabilizers: Layers {early_layers_first10}")
        print(f"   Slow stabilizers:  Layers {late_layers_first10}")
        
        # Check if they alternate
        if set(early_layers_first10) == {0, 3, 5, 7, 9} or set(early_layers_first10) == {0, 2, 4, 6, 8}:
            print("   ⚠️  Pattern: Alternating even/odd layers!")
        else:
            print(f"   Pattern: Not purely alternating")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Stable timestep per layer
    ax = axes[0, 0]
    colors = ['red' if t > late_threshold else 'orange' if t > early_threshold else 'green' 
              for t in stable_timesteps]
    ax.bar(layers, stable_timesteps, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(early_threshold, color='green', linestyle='--', label='Early threshold (100)')
    ax.axhline(late_threshold, color='red', linestyle='--', label='Late threshold (500)')
    ax.set_xlabel('Layer', fontweight='bold', fontsize=12)
    ax.set_ylabel('Stable Timestep', fontweight='bold', fontsize=12)
    ax.set_title('When Each Layer Reached Stability', fontweight='bold', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Percentage through sequence
    ax = axes[0, 1]
    ax.plot(layers, stable_pcts, 'o-', linewidth=2, markersize=6, color='steelblue')
    ax.axhline(10, color='orange', linestyle='--', label='10% (reasonable minimum)')
    ax.axhline(1, color='red', linestyle='--', label='1% (too early)')
    ax.set_xlabel('Layer', fontweight='bold', fontsize=12)
    ax.set_ylabel('% Through Sequence', fontweight='bold', fontsize=12)
    ax.set_title('How Early Did Layers "Stabilize"?', fontweight='bold', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, max(stable_pcts) + 5])
    
    # 3. Final Jaccard at stable point
    ax = axes[1, 0]
    ax.scatter(layers, final_jaccards, s=100, alpha=0.6, c=stable_timesteps, 
               cmap='viridis', edgecolors='black')
    ax.axhline(0.85, color='red', linestyle='--', label='Threshold (0.85)')
    ax.set_xlabel('Layer', fontweight='bold', fontsize=12)
    ax.set_ylabel('Final Jaccard', fontweight='bold', fontsize=12)
    ax.set_title('Jaccard Value When Stopping', fontweight='bold', fontsize=14)
    cbar = plt.colorbar(ax.collections[0], ax=ax, label='Stable Timestep')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 4. Histogram of stable timesteps
    ax = axes[1, 1]
    ax.hist(stable_timesteps, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(mean_stable_t, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_stable_t:.0f}')
    ax.axvline(median_stable_t, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_stable_t:.0f}')
    ax.set_xlabel('Stable Timestep', fontweight='bold', fontsize=12)
    ax.set_ylabel('Number of Layers', fontweight='bold', fontsize=12)
    ax.set_title('Distribution of Stable Timesteps', fontweight='bold', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(run_dir, 'stability_pattern_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {output_path}")
    
    # Create detailed CSV report
    import csv
    csv_path = os.path.join(run_dir, 'stability_detailed.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer', 'stable_timestep', 'stable_pct', 'final_jaccard', 
                        'num_checks', 'category'])
        for i, layer_id in enumerate(layers):
            category = 'LATE' if stable_timesteps[i] > late_threshold else \
                      'MODERATE' if stable_timesteps[i] > early_threshold else 'EARLY'
            writer.writerow([
                layer_id, stable_timesteps[i], stable_pcts[i], 
                final_jaccards[i], num_checks[i], category
            ])
    print(f"✓ Saved detailed data: {csv_path}")
    
    # Hypothesis testing
    print("\n💡 HYPOTHESES")
    print("=" * 80)
    
    # Hypothesis 1: Early layers are more volatile
    first_half = stable_timesteps[:24]
    second_half = stable_timesteps[24:]
    print(f"H1: Early layers (0-23) more volatile than late layers (24-47)?")
    print(f"    Early layers mean: {np.mean(first_half):.1f} timesteps")
    print(f"    Late layers mean:  {np.mean(second_half):.1f} timesteps")
    if np.mean(first_half) > np.mean(second_half):
        print(f"    ✓ CONFIRMED: Early layers take {np.mean(first_half) - np.mean(second_half):.1f} more timesteps")
    else:
        print(f"    ✗ REJECTED: Late layers actually take longer")
    
    # Hypothesis 2: Bimodal distribution
    print(f"\nH2: Bimodal distribution (very fast + very slow)?")
    very_fast = len([t for t in stable_timesteps if t < 50])
    moderate = len([t for t in stable_timesteps if 50 <= t <= 500])
    very_slow = len([t for t in stable_timesteps if t > 500])
    print(f"    Very fast (<50): {very_fast} layers ({very_fast/48*100:.1f}%)")
    print(f"    Moderate (50-500): {moderate} layers ({moderate/48*100:.1f}%)")
    print(f"    Very slow (>500): {very_slow} layers ({very_slow/48*100:.1f}%)")
    if very_fast > moderate and very_slow > 3:
        print(f"    ✓ CONFIRMED: Bimodal distribution detected")
    else:
        print(f"    ✗ REJECTED: Distribution is not clearly bimodal")
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    
    return stability_data, stable_timesteps, stable_pcts

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        exp_dir = f"./experiments/{sys.argv[1]}"
    else:
        exp_dir = "./experiments/first_stable_085"
    
    print(f"Analyzing experiment: {exp_dir}\n")
    analyze_stability_patterns(exp_dir)
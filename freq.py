"""
Find which row indices are most commonly pruned across all layers.
"""
import torch
import glob
import numpy as np
import os

overlap_dir = "experiments/m370m_ssm50_mask/2025-10-14_01-09-26/overlap"

# Get only directories, not files
all_items = glob.glob(f"{overlap_dir}/*")
layer_dirs = sorted([d for d in all_items if os.path.isdir(d) and 'layer' in os.path.basename(d)])

print(f"Found {len(layer_dirs)} layer directories")

# Track: for each row, count how many layers fully prune it
row_prune_count = np.zeros(2048)

for layer_dir in layer_dirs:
    layer_name = os.path.basename(layer_dir)
    mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
    
    if not os.path.exists(mask_path):
        print(f"Skipping {layer_name} - no mask file")
        continue
    
    mask = torch.load(mask_path, weights_only=True)  # True=keep, False=prune
    pruned = ~mask  # True=pruned
    
    # For each row, check if fully pruned
    for row_idx in range(2048):
        if pruned[row_idx].all():  # All 16 elements pruned
            row_prune_count[row_idx] += 1
    
    print(f"Processed {layer_name}")

# Find most commonly pruned rows
most_pruned_indices = np.argsort(row_prune_count)[::-1][:50]

print("\n" + "="*70)
print("Top 50 most commonly pruned rows:")
print("="*70)
for rank, row_idx in enumerate(most_pruned_indices):
    count = row_prune_count[row_idx]
    if count == 0:
        break
    print(f"{rank+1:3d}. Row {row_idx:4d}: fully pruned in {int(count):2d}/48 layers ({count/48*100:5.1f}%)")

print("\n" + "="*70)
print("SUMMARY:")
print("="*70)
print(f"Rows pruned in 40+ layers: {(row_prune_count >= 40).sum()}")
print(f"Rows pruned in 30-39 layers: {((row_prune_count >= 30) & (row_prune_count < 40)).sum()}")
print(f"Rows pruned in 20-29 layers: {((row_prune_count >= 20) & (row_prune_count < 30)).sum()}")
print(f"Rows pruned in 10-19 layers: {((row_prune_count >= 10) & (row_prune_count < 20)).sum()}")
print(f"Rows pruned in 1-9 layers:   {((row_prune_count >= 1) & (row_prune_count < 10)).sum()}")
print(f"Rows never fully pruned:     {(row_prune_count == 0).sum()}")
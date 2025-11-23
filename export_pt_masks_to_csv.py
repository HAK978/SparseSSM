import torch
import numpy as np
import pandas as pd
import os
import glob

def export_masks_to_csv(experiment_dir):
    """
    For each layer folder, convert the mask_final_bool.pt file
    into a human-readable CSV showing the actual mask pattern
    """
    
    # Find experiment directory
    run_dirs = glob.glob(os.path.join(experiment_dir, "20*"))
    if not run_dirs:
        print(f"No run directories found in {experiment_dir}")
        return
    
    run_dir = sorted(run_dirs)[-1]
    overlap_dir = os.path.join(run_dir, "overlap")
    
    print("=" * 80)
    print("EXPORTING MASKS TO CSV FILES")
    print("=" * 80)
    print(f"Processing: {overlap_dir}\n")
    
    for layer_id in range(48):
        layer_dir = os.path.join(overlap_dir, f"layer{layer_id:02d}")
        mask_path = os.path.join(layer_dir, "mask_final_bool.pt")
        
        if not os.path.exists(mask_path):
            print(f"⚠️  Layer {layer_id}: mask file not found, skipping")
            continue
        
        # Load mask
        mask = torch.load(mask_path, weights_only=True)
        mask_np = mask.numpy().astype(int)  # Convert True/False to 1/0
        
        rows, cols = mask_np.shape
        
        # Create DataFrame
        # Rows = state dimensions (0-2047)
        # Columns = expansion factors (0-15)
        df = pd.DataFrame(
            mask_np,
            columns=[f'col_{i}' for i in range(cols)],
            index=range(rows)
        )
        df.index.name = 'row'
        
        # Save as CSV
        csv_path = os.path.join(layer_dir, "mask_values.csv")
        df.to_csv(csv_path)
        
        # Also save a transposed version (might be easier to read in some tools)
        csv_path_T = os.path.join(layer_dir, "mask_values_transposed.csv")
        df.T.to_csv(csv_path_T)
        
        # Create a summary view showing row status
        row_density = mask_np.mean(axis=1)
        row_status = []
        for i, density in enumerate(row_density):
            if density == 0.0:
                status = "fully_pruned"
            elif density == 1.0:
                status = "fully_kept"
            else:
                status = f"mixed_{int(density*16)}/16"  # e.g., "mixed_8/16"
            row_status.append(status)
        
        df_summary = pd.DataFrame({
            'row': range(rows),
            'density': row_density,
            'status': row_status,
            'params_kept': mask_np.sum(axis=1),
            'params_pruned': cols - mask_np.sum(axis=1)
        })
        
        summary_csv = os.path.join(layer_dir, "mask_row_summary.csv")
        df_summary.to_csv(summary_csv, index=False)
        
        # Calculate statistics
        fully_pruned = (row_density == 0).sum()
        fully_kept = (row_density == 1.0).sum()
        mixed = rows - fully_pruned - fully_kept
        structured_pct = (fully_pruned + fully_kept) / rows * 100
        
        print(f"✓ Layer {layer_id:2d}: Exported {rows}×{cols} mask "
              f"({structured_pct:5.1f}% structured, {fully_pruned:4d} pruned, {fully_kept:4d} kept)")
    
    print(f"\n{'='*80}")
    print("COMPLETE!")
    print(f"{'='*80}")
    print(f"\nGenerated files in each layer folder:")
    print(f"  - mask_values.csv (full 2048×16 matrix)")
    print(f"  - mask_values_transposed.csv (16×2048 matrix)")
    print(f"  - mask_row_summary.csv (row-by-row summary)")
    print(f"\nFile format:")
    print(f"  1 = parameter kept (non-zero)")
    print(f"  0 = parameter pruned (zeroed out)")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        exp_dir = f"./experiments/{sys.argv[1]}"
    else:
        exp_dir = "./experiments/m370m_ssm50_mask"
    
    print(f"Processing experiment: {exp_dir}\n")
    export_masks_to_csv(exp_dir)
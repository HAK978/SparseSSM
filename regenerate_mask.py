"""
Manually regenerate mask_structure_summary.csv with debug output
"""

import os
import sys
import json
import csv
import glob
import numpy as np
import logging

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


def write_layer_summary_debug(overlap_dir: str, output_dir: str):
    """
    Regenerate summaries with debug output
    """
    summary_path = os.path.join(output_dir, "layer_summary.csv")
    outliers_path = os.path.join(output_dir, "overlap_outliers.csv")
    structure_path = os.path.join(output_dir, "mask_structure_summary.csv")

    csv_files = sorted(glob.glob(os.path.join(overlap_dir, "overlap_layer_*.csv")))
    if not csv_files:
        logger.error(f"No overlap CSVs found in {overlap_dir}")
        return

    logger.info(f"Found {len(csv_files)} overlap CSV files")

    rows_summary = []
    rows_outliers = []
    rows_structure = []

    for fpath in csv_files:
        base = os.path.basename(fpath)
        try:
            # Extract layer ID from filename like "overlap_layer_0.csv"
            layer_id = int(base.split("_")[-1].split(".")[0])
        except Exception as e:
            logger.warning(f"Could not parse layer ID from {base}: {e}")
            layer_id = -1

        logger.debug(f"Processing {base} → layer_id={layer_id}")

        # Load overlap CSV
        data = []
        with open(fpath, "r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                j = float(r["jaccard"])
                ir = float(r.get("intersection_rate", 0.0))
                inter = int(r["intersection"])
                union = int(r["union"])
                t = int(r["t"])
                tp1 = int(r["t_plus_1"])
                data.append((t, tp1, j, ir, inter, union))

        if not data:
            logger.warning(f"Layer {layer_id}: No data in overlap CSV")
            continue

        arr = np.array(data, dtype=float)
        jacc = arr[:, 2]
        irate = arr[:, 3]
        inter = arr[:, 4]
        union = arr[:, 5]
        micro_j = (inter.sum() / union.sum()) if union.sum() > 0 else float("nan")

        rows_summary.append({
            "layer": layer_id,
            "windows": len(data),
            "jaccard_mean": float(np.mean(jacc)),
            "jaccard_median": float(np.median(jacc)),
            "jaccard_min": float(np.min(jacc)),
            "jaccard_max": float(np.max(jacc)),
            "jaccard_std": float(np.std(jacc)),
            "intersection_rate_mean": float(np.mean(irate)),
            "intersection_rate_median": float(np.median(irate)),
            "micro_jaccard": float(micro_j),
        })

        # Outliers: 5 lowest and 5 highest
        k = min(5, len(data))
        idx_sorted = np.argsort(jacc)
        lows = idx_sorted[:k]
        highs = idx_sorted[-k:][::-1]
        for idx in list(lows) + list(highs):
            t, tp1, j, ir, inter_v, union_v = data[idx]
            rows_outliers.append({
                "layer": layer_id,
                "t": int(t),
                "t_plus_1": int(tp1),
                "jaccard": float(j),
                "intersection_rate": float(ir),
                "intersection": int(inter_v),
                "union": int(union_v),
            })

        # Load spatial structure stats
        layer_dir = os.path.join(overlap_dir, f"layer{layer_id:02d}")
        struct_file = os.path.join(layer_dir, "mask_structure.json")
        
        logger.debug(f"Layer {layer_id}: Looking for {struct_file}")
        logger.debug(f"  layer_dir exists? {os.path.exists(layer_dir)}")
        logger.debug(f"  struct_file exists? {os.path.exists(struct_file)}")
        
        if os.path.isfile(struct_file):
            try:
                with open(struct_file, "r") as f:
                    struct = json.load(f)
                
                # Validate structure
                required_fields = ["layer", "K", "sparsity", "row_density_mean"]
                missing = [f for f in required_fields if f not in struct]
                if missing:
                    logger.error(f"Layer {layer_id}: Missing fields in structure: {missing}")
                else:
                    rows_structure.append(struct)
                    logger.info(f"✓ Layer {layer_id}: Successfully loaded structure (K={struct.get('K', '?')})")
            except json.JSONDecodeError as e:
                logger.error(f"Layer {layer_id}: JSON decode error in {struct_file}: {e}")
            except Exception as e:
                logger.error(f"Layer {layer_id}: Unexpected error loading {struct_file}: {e}")
        else:
            logger.warning(f"✗ Layer {layer_id}: File not found: {struct_file}")
            # List what IS in the directory
            if os.path.exists(layer_dir):
                files = os.listdir(layer_dir)
                logger.debug(f"  Files in {layer_dir}: {files}")

    # Report what we collected
    logger.info("="*60)
    logger.info(f"Collection Summary:")
    logger.info(f"  Overlap summaries: {len(rows_summary)}")
    logger.info(f"  Outlier entries: {len(rows_outliers)}")
    logger.info(f"  Structure entries: {len(rows_structure)}")  # ← KEY
    logger.info("="*60)

    # Write overlap summary
    fieldnames_sum = [
        "layer", "windows",
        "jaccard_mean", "jaccard_median", "jaccard_min", "jaccard_max", "jaccard_std",
        "intersection_rate_mean", "intersection_rate_median",
        "micro_jaccard",
    ]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_sum)
        w.writeheader()
        for r in sorted(rows_summary, key=lambda x: x["layer"]):
            w.writerow(r)
    logger.info(f"✓ Wrote {summary_path}")

    # Write outliers
    fieldnames_out = ["layer", "t", "t_plus_1", "jaccard", "intersection_rate", "intersection", "union"]
    with open(outliers_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_out)
        w.writeheader()
        for r in rows_outliers:
            w.writerow(r)
    logger.info(f"✓ Wrote {outliers_path}")

    # Write spatial structure summary
    if rows_structure:
        fieldnames_struct = [
            "layer", "K", "total_params", "params_kept", "params_pruned", "sparsity",
            "row_density_mean", "row_density_std", "row_density_min", "row_density_max",
            "rows_fully_pruned", "rows_fully_kept",
            "col_density_mean", "col_density_std", "col_density_min", "col_density_max",
            "cols_fully_pruned", "cols_fully_kept",
        ]
        
        with open(structure_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_struct, extrasaction='ignore')  # ← Add this!
            w.writeheader()
            for r in sorted(rows_structure, key=lambda x: x["layer"]):
                w.writerow(r)
        
        # Check if all required fields exist in the data
        for i, r in enumerate(rows_structure):
            missing = [f for f in fieldnames_struct if f not in r]
            if missing:
                logger.warning(f"Row {i} (layer {r.get('layer', '?')}): Missing fields: {missing}")
        
        with open(structure_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_struct, extrasaction='ignore')
            w.writeheader()
            for r in sorted(rows_structure, key=lambda x: x["layer"]):
                w.writerow(r)
        logger.info(f"✓ Wrote {structure_path} with {len(rows_structure)} layers")
        
        # Show file size
        size = os.path.getsize(structure_path)
        logger.info(f"  File size: {size} bytes")
    else:
        logger.error("❌ No structure data collected! Writing header-only file.")
        fieldnames_struct = [
            "layer", "K", "total_params", "params_kept", "params_pruned", "sparsity",
            "row_density_mean", "row_density_std", "row_density_min", "row_density_max",
            "rows_fully_pruned", "rows_fully_kept",
            "col_density_mean", "col_density_std", "col_density_min", "col_density_max",
            "cols_fully_pruned", "cols_fully_kept",
        ]
        with open(structure_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_struct, extrasaction='ignore')
            w.writeheader()
        logger.warning(f"✓ Wrote empty {structure_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python regenerate_mask_structure_summary.py <experiment_name>")
        print("\nExample:")
        print("  python regenerate_mask_structure_summary.py m370m_ssm50_mask")
        sys.exit(1)
    
    experiment_name = sys.argv[1]
    base_dir = "./experiments"
    exp_path = os.path.join(base_dir, experiment_name)
    
    if not os.path.exists(exp_path):
        logger.error(f"Experiment not found: {exp_path}")
        sys.exit(1)
    
    # Find run directory
    run_dirs = [d for d in os.listdir(exp_path) if os.path.isdir(os.path.join(exp_path, d))]
    if not run_dirs:
        logger.error(f"No run directories found in {exp_path}")
        sys.exit(1)
    
    run_dir = os.path.join(exp_path, run_dirs[0])
    overlap_dir = os.path.join(run_dir, "overlap")
    
    if not os.path.exists(overlap_dir):
        logger.error(f"Overlap directory not found: {overlap_dir}")
        sys.exit(1)
    
    logger.info(f"Processing experiment: {experiment_name}")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Overlap directory: {overlap_dir}")
    logger.info("="*60)
    
    write_layer_summary_debug(overlap_dir, run_dir)
    
    logger.info("="*60)
    logger.info("Done!")
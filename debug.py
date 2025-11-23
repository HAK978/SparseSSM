"""
Debug script to check if mask_structure.json files exist and are being created correctly
"""

import os
import json
import glob

def check_experiment_structure(experiment_name):
    """Check the structure of an experiment directory"""
    base_dir = "./experiments"
    exp_path = os.path.join(base_dir, experiment_name)
    
    if not os.path.exists(exp_path):
        print(f"❌ Experiment directory not found: {exp_path}")
        return
    
    print(f"✓ Found experiment: {exp_path}\n")
    
    # Find run directory (timestamped)
    run_dirs = [d for d in os.listdir(exp_path) if os.path.isdir(os.path.join(exp_path, d))]
    if not run_dirs:
        print("❌ No run directories found")
        return
    
    run_dir = os.path.join(exp_path, run_dirs[0])
    print(f"✓ Found run directory: {run_dir}\n")
    
    # Check for overlap directory
    overlap_dir = os.path.join(run_dir, "overlap")
    if not os.path.exists(overlap_dir):
        print(f"❌ Overlap directory not found: {overlap_dir}")
        return
    
    print(f"✓ Found overlap directory: {overlap_dir}\n")
    
    # Check for overlap CSV files
    csv_files = sorted(glob.glob(os.path.join(overlap_dir, "overlap_layer_*.csv")))
    print(f"Found {len(csv_files)} overlap CSV files:")
    for csv_file in csv_files[:5]:  # Show first 5
        print(f"  - {os.path.basename(csv_file)}")
    if len(csv_files) > 5:
        print(f"  ... and {len(csv_files) - 5} more")
    print()
    
    # Check for layer subdirectories
    layer_dirs = sorted([d for d in os.listdir(overlap_dir) 
                        if os.path.isdir(os.path.join(overlap_dir, d)) and d.startswith("layer")])
    
    if not layer_dirs:
        print("❌ No layer subdirectories found!")
        print("\n🔍 ISSUE IDENTIFIED:")
        print("   The layer subdirectories (layer00, layer01, etc.) don't exist.")
        print("   This means the mask structure analysis isn't being saved.\n")
        print("💡 SOLUTION:")
        print("   The issue is likely that self.layer_dir is None when _analyze_mask_structure() is called.")
        print("   Check that save_dir and layer_idx are properly set in the SparseSSM constructor.")
        return
    
    print(f"✓ Found {len(layer_dirs)} layer subdirectories:")
    for layer_dir in layer_dirs[:5]:
        print(f"  - {layer_dir}")
    if len(layer_dirs) > 5:
        print(f"  ... and {len(layer_dirs) - 5} more")
    print()
    
    # Check each layer directory for mask_structure.json
    print("Checking for mask_structure.json files:\n")
    found_count = 0
    missing_count = 0
    
    for layer_dir_name in layer_dirs:
        layer_path = os.path.join(overlap_dir, layer_dir_name)
        struct_file = os.path.join(layer_path, "mask_structure.json")
        
        if os.path.exists(struct_file):
            found_count += 1
            # Load and validate
            try:
                with open(struct_file, 'r') as f:
                    data = json.load(f)
                print(f"✓ {layer_dir_name}/mask_structure.json - OK (layer {data.get('layer', '?')})")
            except Exception as e:
                print(f"⚠ {layer_dir_name}/mask_structure.json - EXISTS but ERROR: {e}")
        else:
            missing_count += 1
            print(f"❌ {layer_dir_name}/mask_structure.json - MISSING")
            
            # Check what files ARE in this directory
            files_in_dir = os.listdir(layer_path)
            if files_in_dir:
                print(f"   Files present: {', '.join(files_in_dir)}")
            else:
                print(f"   Directory is empty!")
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Found: {found_count} mask_structure.json files")
    print(f"  Missing: {missing_count} mask_structure.json files")
    print(f"{'='*60}\n")
    
    if missing_count > 0:
        print("🔍 DIAGNOSIS:")
        print("   Some or all mask_structure.json files are missing.")
        print("\n💡 POSSIBLE CAUSES:")
        print("   1. Pruning is still in progress (files created one layer at a time)")
        print("   2. _analyze_mask_structure() is not being called")
        print("   3. self.layer_dir is None (check SparseSSM initialization)")
        print("   4. There's an exception in _analyze_mask_structure() being silently caught")
        print("\n🔧 DEBUG STEPS:")
        print("   1. Check if pruning has finished:")
        print("      tail -f experiments/*/*/log.txt")
        print("   2. Add debug prints to _analyze_mask_structure():")
        print("      print(f'Saving mask structure for layer {self.layer_idx} to {self.layer_dir}')")
        print("   3. Check for exceptions in the log file")
    else:
        print("✓ All mask_structure.json files found!")
        print("\n🔍 If mask_structure_summary.csv is still empty:")
        print("   1. Check that write_layer_summary() is being called")
        print("   2. Add debug prints in write_layer_summary():")
        print("      print(f'Found {len(rows_structure)} structure files')")
    
    # Check for summary files
    print(f"\n{'='*60}")
    print("Checking summary files:")
    print(f"{'='*60}\n")
    
    summary_files = {
        "layer_summary.csv": "Temporal overlap summary",
        "overlap_outliers.csv": "Temporal overlap outliers", 
        "mask_structure_summary.csv": "Spatial structure summary"
    }
    
    for filename, description in summary_files.items():
        filepath = os.path.join(run_dir, filename)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            if size > 100:  # More than just header
                print(f"✓ {filename} - OK ({size} bytes)")
            else:
                print(f"⚠ {filename} - EXISTS but EMPTY or header only ({size} bytes)")
        else:
            print(f"❌ {filename} - NOT FOUND")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python debug_mask_structure.py <experiment_name>")
        print("\nExample:")
        print("  python debug_mask_structure.py sparsessm_mask_analysis")
        print("\nAvailable experiments:")
        
        base_dir = "./experiments"
        if os.path.exists(base_dir):
            experiments = [d for d in os.listdir(base_dir) 
                          if os.path.isdir(os.path.join(base_dir, d))]
            for exp in sorted(experiments):
                print(f"  - {exp}")
        sys.exit(1)
    
    experiment_name = sys.argv[1]
    check_experiment_structure(experiment_name)
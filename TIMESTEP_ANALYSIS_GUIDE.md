# Timestep Evolution Analysis Guide

This guide explains how to analyze how SSM pruning masks evolve across timesteps to identify structural patterns.

## Overview

The original SparseSSM paper shows that pruning decisions are made by aggregating importance across all L=2048 timesteps. But **when** do the patterns emerge? **What** kind of structure appears? This analysis helps answer those questions.

## Quick Start

### Step 1: Run Pruning with Timestep Recording

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    checkpoints/mamba-370m-hf wikitext2 \
    --experiment_name timestep_analysis_layer0_demo \
    --method sparsessm_timestep_analysis \
    --sparsity 0.5 \
    --nsamples 64 \
    --minlayer 0 \
    --maxlayer 1 \
    --prune_A True
```

**Important Options:**
- `--method sparsessm_timestep_analysis` - Uses the new timestep-recording variant
- `--minlayer 0 --maxlayer 1` - Analyze just one layer (layer 0) to save time/disk
- Add `--timestep_save_every 10` to save every 10th timestep (default=10)

**Disk Usage Warning:**
- Each mask is ~32KB (for 2048x16 matrix)
- Saving every 10 timesteps = ~205 masks = ~6.5MB per layer
- Saving every timestep = 2048 masks = ~65MB per layer

### Step 2: Visualize the Evolution

```bash
python analyze_timestep_evolution.py \
    experiments/timestep_analysis_layer0_demo/YYYY-MM-DD_HH-MM-SS/timestep_analysis \
    --layer 0
```

This will create visualizations in `timestep_visualizations/`:
- `layer00_mask_evolution.png` - How the mask looks at different timesteps
- `layer00_structural_evolution.png` - Metrics tracking pattern emergence
- `layer00_column_evolution.png` - Column-wise sparsity over time
- `layer00_pattern_emergence.json` - When patterns stabilize

## What to Look For

### 1. **Row-wise Structure**
- Does the number of fully-pruned rows increase over timesteps?
- At what timestep does this stabilize?

### 2. **Column-wise Structure** (Key for SSM!)
- Which state dimensions (columns) get pruned early vs late?
- Do certain columns consistently get pruned?
- This relates to your earlier column_analysis.py findings!

### 3. **Spatial Patterns**
- Do rectangular blocks emerge?
- How early in the sequence?

### 4. **Convergence**
- At what timestep does the mask stop changing significantly?
- Is this consistent with your `sparsessm_first_stable` findings?

## Understanding the Timestep Concept

### What is a Timestep?

When Mamba processes a sequence:
```
t=0    : Process token 1  → hidden state h₀
t=1    : Process token 2  → hidden state h₁ = ΔA₁ ⊙ h₀ + ...
t=2    : Process token 3  → hidden state h₂ = ΔA₂ ⊙ h₁ + ...
...
t=2047 : Process token 2048 → hidden state h₂₀₄₇
```

### Why L=2048 Always?

- Mamba-370M was trained with seqlen=2048
- During calibration, you use 64 samples of 2048 tokens each
- Each sample is processed sequentially through all 2048 timesteps

### The Voting Algorithm

At each timestep t, SparseSSM:
1. Computes importance: `score = A_log² * h_{t-1}²`
2. Finds K least important elements → "vote to prune these"
3. Accumulates votes across ALL timesteps
4. Final mask = K most-voted elements

Your analysis shows **how these votes accumulate over time**.

## Comparing With Your Existing Analysis

### Your Layer-wise Analysis (Already Done)
```python
compare_early_late_layers.py  # Compares Layer 0 vs Layer 31 vs Layer 47
column_analysis.py             # Shows which columns are heavily pruned
spatial_clustering.py          # Finds spatial patterns in final masks
```

### This New Timestep Analysis
```python
analyze_timestep_evolution.py  # Shows how Layer 0's mask evolves from t=0 to t=2047
```

**They're complementary!**
- Layer-wise: "Do early layers (0-11) behave differently than late layers (24-47)?"
- Timestep-wise: "For Layer 0, at what timestep t does structure emerge?"

## Advanced Usage

### Analyze Multiple Layers

```bash
# Run pruning on layers 0, 15, 31
CUDA_VISIBLE_DEVICES=0 python main.py \
    checkpoints/mamba-370m-hf wikitext2 \
    --experiment_name timestep_multi_layer \
    --method sparsessm_timestep_analysis \
    --sparsity 0.5 \
    --nsamples 64 \
    --minlayer 0 \
    --maxlayer 32 \
    --prune_A True

# Visualize all
python analyze_timestep_evolution.py \
    experiments/timestep_multi_layer/.../timestep_analysis
```

### Save Every Timestep (Heavy!)

```bash
# Add this to main.py arguments parsing or modify directly
# Then save ALL timesteps:
CUDA_VISIBLE_DEVICES=0 python main.py \
    ... \
    --timestep_save_every 1  # Save every single timestep
```

### Custom Analysis

The saved masks are PyTorch tensors, easy to load:

```python
import torch
import glob

# Load all masks for layer 0
mask_files = sorted(glob.glob("experiments/.../timestep_analysis/layer00/timestep_masks/mask_t*.pt"))

for mask_file in mask_files:
    t = int(mask_file.split('_t')[1].split('.pt')[0])
    mask = torch.load(mask_file, weights_only=True)  # Shape: (2048, 16)

    # Your custom analysis here
    print(f"t={t}: {mask.sum().item()} elements kept")
```

## Expected Findings

Based on the paper and your existing analysis, you might find:

1. **Early convergence** in some layers (structure appears by t=100-500)
2. **Column preferences** emerge early and stay consistent
3. **Row structure** develops more gradually
4. **Layer-specific patterns**:
   - Early layers (0-11): More volatile, later convergence
   - Late layers (24-47): Faster convergence, more structured

## Presenting to Your Professor

### Key Visualizations to Show

1. **Mask Evolution Grid** (`layer00_mask_evolution.png`)
   - Shows 12 snapshots from t=0 to t=2047
   - Visual proof of when structure emerges

2. **Structural Metrics** (`layer00_structural_evolution.png`)
   - Quantitative tracking of row/column patterns
   - Shows convergence behavior

3. **Column Evolution** (`layer00_column_evolution.png`)
   - Heatmap showing which columns get pruned over time
   - Connects to your earlier column_analysis findings

4. **Pattern Emergence JSON**
   - Exact timestep when structure stabilizes
   - Comparison across layers

### Questions to Address

1. **When does structure emerge?**
   - "By timestep X, the mask has stabilized"

2. **What structure?**
   - "Column Y is consistently pruned across all timesteps"
   - "Rows exhibit spatial clustering by timestep Z"

3. **Can we use this to make pruning faster?**
   - "If structure emerges by t=500, we could stop early"
   - This connects to your `sparsessm_first_stable` variant!

## Next Steps for Research

1. **Compare timestep evolution across layers**
   - Do early layers (0-11) converge later than late layers (24-47)?

2. **Correlation with your summation method**
   - Since summation performed best, how does it relate to timestep patterns?

3. **Efficiency improvements**
   - If patterns emerge early, can we:
     - Use fewer calibration samples?
     - Stop processing early timesteps?
     - Use first-stable approach more aggressively?

## Troubleshooting

### "No timestep_masks directory found"
- Make sure you used `--method sparsessm_timestep_analysis`
- Check the experiment output directory path

### "Disk full" error
- Reduce `--timestep_save_every` (try 20 or 50)
- Analyze fewer layers (use `--minlayer` and `--maxlayer`)

### Slow visualization
- Start with one layer: `--layer 0`
- The script loads all masks into memory

## Files Created

```
SparseSSM/
├── prune/
│   └── sparsessm_timestep_analysis.py   # New pruning variant
├── analyze_timestep_evolution.py         # Visualization script
├── TIMESTEP_ANALYSIS_GUIDE.md           # This file
└── experiments/
    └── timestep_analysis_*/
        └── timestep_analysis/
            └── layer00/
                ├── timestep_masks/
                │   ├── mask_t0000.pt      # Mask at t=0
                │   ├── mask_t0010.pt      # Mask at t=10
                │   └── ...
                └── timestep_analysis_summary.json
```

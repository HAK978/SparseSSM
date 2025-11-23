# Dual-Mask Slides Update Summary

## Changes Made

### 1. Updated Perplexity Score
- **Old**: "PPL = 200+ (significantly worse)"
- **New**: "PPL = 276.85 (significantly worse)"
- **Source**: `/home/hkute/s3m/SparseSSM/experiments/dual_mask_50_fixed/2025-11-04_15-54-03/perplexity_results.json`

### 2. Added Stability Pre-computation Section (NEW - 3 slides)

#### Slide: "Step 3: Pre-Computing Stability Timesteps"
- Explains that `first_stable` experiment must be run first
- Shows the command to run the stability detection:
  ```bash
  python main.py state-spaces/mamba-370m wikitext2 \
    --method sparsessm_first_stable \
    --sparsity 0.5 \
    --stability_threshold 0.85
  ```
- Lists the 5-step process for computing stability timesteps

#### Slide: "Step 3: Stability Detection Algorithm"
- Shows the actual code from `sparsessm_first_stable.py:47-73`
- Explains the Jaccard similarity computation
- Shows how stability is detected when Jaccard ≥ 0.85

#### Slide: "Step 3: Example Stability Data"
- Shows real example from `stability_layer_11.json`
- Layer 11 stabilizes at t=44 (2.15% through sequence)
- Shows the Jaccard values progression: 0.331 → 0.573 → ... → 0.851

#### Slide: "Step 3: Load Stability Data" (Modified)
- Original slide explaining how dual_mask loads the pre-computed data
- Added explanation of why pre-computation is done separately

### 3. Updated Results Section

#### Enhanced "Experimental Results" Slide
- Updated PPL to exact value: 276.85
- Updated percentage: +1336% (was +940%)
- Added configuration details:
  - Model: Mamba-370M
  - Dataset: WikiText2
  - Sparsity: 50%
  - Stability threshold: 0.85

#### New "Why Dual-Mask Failed: Analysis" Slide
- **Hypothesis 1**: State Continuity Violation
  - Changing A at each timestep disrupts smooth state trajectory
- **Hypothesis 2**: Voting Averages Out Noise
  - Standard SparseSSM has 2048 timesteps voting
  - Dual-mask has no noise cancellation
- **Hypothesis 3**: Overfitting to Calibration Data
  - Per-timestep masks too specific

### 4. Updated Flow Diagram
- Added prerequisite step (yellow box with dashed border):
  - "0. Pre-compute stability (first_stable)"
  - Links to `sparsessm_first_stable.py`
- Shows dashed arrow from prerequisite to main flow
- Makes clear this is a separate experiment run first

### 5. Updated File Reference Summary
- Added stability pre-computation entries (in blue):
  - Stability pre-computation: `prune/sparsessm_first_stable.py:16-230`
  - Stability detection: `prune/sparsessm_first_stable.py:47-73`
- Added note: "Blue entries: Prerequisite step (run separately first)"

## Slide Count
- **Original**: ~28 slides
- **Updated**: ~31 slides (added 3 new slides for stability explanation)

## Key Files Referenced

### New File Added to Slides
- `prune/sparsessm_first_stable.py` - The script that pre-computes stability timesteps

### Real Data Shown
- `experiments/first_stable_085/2025-10-15_01-54-13/stability/stability_layer_11.json`
- `experiments/dual_mask_50_fixed/2025-11-04_15-54-03/perplexity_results.json`

## How to Compile
```bash
pdflatex dual_mask_slides.tex
pdflatex dual_mask_slides.tex  # Run twice for proper references
```

## Summary of Implementation Flow (Now Complete)

### Prerequisite (Run Once)
```bash
# Step 0: Generate stability data
python main.py state-spaces/mamba-370m wikitext2 \
  --method sparsessm_first_stable \
  --sparsity 0.5 \
  --stability_threshold 0.85

# Output: experiments/first_stable_085/.../stability/stability_layer_X.json
```

### Main Dual-Mask Experiment
```bash
# Uses pre-computed stability data
python main.py state-spaces/mamba-370m wikitext2 \
  --method dual_mask \
  --sparsity 0.5

# Result: PPL = 276.85 (vs baseline 19.27)
```

## Notes
- Slides are now complete with full explanation of how stability timesteps are obtained
- Includes exact PPL value (276.85)
- Shows real code and data examples
- Explains why the method failed despite theoretical motivation
- Flow diagram clearly shows the two-step process

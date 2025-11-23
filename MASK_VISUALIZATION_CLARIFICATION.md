# Mask Visualization Clarification

## Two Different Experiments

### 1. **timestep_analysis** Experiment (Original GIF)
**Location:** `experiments/timestep_full_resolution/2025-11-01_17-19-51/timestep_analysis/layer00/timestep_masks/`

**Purpose:** Analyze how pruning decisions change across timesteps

**What it does:**
- For each timestep t, computes which parameters would be pruned
- Saves mask showing pruning decision at that specific timestep
- **Does NOT actually prune** - just records for analysis
- These masks show the evolution of pruning decisions

**Results:**
- ✅ Masks differ significantly across timesteps
- 5-50% of elements change between consecutive timesteps
- Early timesteps (t=0 vs t=10): 49.68% different
- Later timesteps: 5-7% different (converging to stability)

**GIF:** `mask_evolution_animation.gif` (32.7 MB) - **Shows real variation!**

### 2. **dual_mask** Experiment (New GIF Generated)
**Location:** `experiments/dual_mask_50_fixed/2025-11-04_15-54-03/dual_masks/layer01/dual_masks/`

**Purpose:** Actually prune using different masks per timestep

**What it does:**
- Generates masks to use during forward pass
- Each timestep before stability gets its own mask
- After stability, one mask for all remaining timesteps
- **Actually applies these masks** during inference

**Results:**
- ❌ All masks are IDENTICAL (0% difference)
- Bug: Not using hidden states for calibration
- Using input embeddings instead (wrong!)
- Defeats entire purpose of dual-mask method

**GIF:** `mask_evolution_animation.gif` (1.7 MB) - **Shows no variation (all identical)**

## Your Questions Answered

### Q1: "Even if they reach stability, there will still be differences somewhat right?"

**You're absolutely correct!** The timestep_analysis experiment proves this:

Even late in the sequence (after supposed stability), masks still differ by 5-7%. They **converge but don't become identical**.

Example from timestep_analysis:
```
t=1500 vs t=2000: Differences=2190 (6.68%)
t=2000 vs t=2047: Differences=1800 (5.49%)
```

This is the **expected behavior** - masks showing actual temporal variation in importance.

### Q2: "The original GIF was in a different folder, did you change that script?"

**No, I didn't change the script!** The script (`visualize_all_timestep_masks.py`) is the same.

The confusion is that there are **two different sources of masks**:

1. **Original GIF** (from timestep_analysis):
   - Shows per-timestep pruning decisions for analysis
   - Masks actually vary (correct!)
   - This is what you saw before

2. **New GIF** (from dual_mask I just generated):
   - Shows masks that would be used for dual-mask pruning
   - All identical (bug!)
   - This is what I generated today

### Q3: "I want the GIF to only be about masks changing with timestep, not dual masks"

**Ah! You want the GIF from the `timestep_analysis` experiment!**

That's the original one showing real temporal variation:
```
experiments/timestep_full_resolution/2025-11-01_17-19-51/timestep_analysis/layer00/timestep_masks/mask_evolution_animation.gif
```

This GIF shows:
- How pruning decisions evolve across ALL 2048 timesteps
- Real variation (masks change significantly)
- Convergence toward stability
- **Nothing to do with dual-mask implementation**

## Summary

| Experiment | Purpose | Masks Vary? | GIF Location | Size |
|------------|---------|-------------|--------------|------|
| **timestep_analysis** | Analyze temporal patterns | ✅ Yes (5-50%) | `.../timestep_analysis/layer00/timestep_masks/` | 32.7 MB |
| **dual_mask** | Actual pruning method | ❌ No (0% - bug!) | `.../dual_masks/layer01/dual_masks/` | 1.7 MB |

## The Script

**Same script for both:** `visualize_all_timestep_masks.py`

Usage:
```bash
# For timestep analysis (shows variation)
python visualize_all_timestep_masks.py experiments/timestep_full_resolution/.../timestep_masks/

# For dual_mask (shows bug - no variation)
python visualize_all_timestep_masks.py experiments/dual_mask_50_fixed/.../dual_masks/
```

The script just reads `.pt` files and creates GIFs. The difference in results comes from **what generated the masks**, not the visualization script.

## Recommendation

For your presentation/analysis of temporal variation:
- **Use the timestep_analysis GIF** (original)
- Shows real mask evolution across timesteps
- Demonstrates convergence to stability
- Unrelated to dual-mask bug

The dual-mask GIF is only useful to show the bug (all masks identical).

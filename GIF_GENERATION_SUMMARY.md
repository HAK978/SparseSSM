# Dual-Mask GIF Generation Summary

## GIF Location

**Generated GIF:**
```
/home/hkute/s3m/SparseSSM/experiments/dual_mask_50_fixed/2025-11-04_15-54-03/dual_masks/layer01/dual_masks/mask_evolution_animation.gif
```

**Size:** 1.7 MB

## Layer Selection

Layer 1 was chosen because it has the most masks:
- **Stability timestep:** 1403 (out of 2048 total timesteps = 68.5% of sequence)
- **Number of masks:** 1404 (timesteps 0 to 1403)
- **Matrix shape:** 2048 × 16 (D × N)

Other layers stabilize much earlier:
- Layer 0: t=4 (0.2% of sequence)
- Layer 11: t=44 (2.1% of sequence)
- Layer 1 is an outlier with late stability

## Generated Visualizations

The script created 5 files in the same directory:

1. **mask_evolution_animation.gif** - Animated GIF showing mask changes over time
2. **mask_evolution_grid.png** - Grid of 20 evenly-spaced snapshots
3. **element_changes_heatmap.png** - Heatmap showing when/where elements change
4. **temporal_evolution_heatmap.png** - Per-column temporal patterns
5. **statistics_over_time.png** - Sparsity and change rate over time

## Critical Finding: Masks Are Identical!

**Analysis revealed all masks are identical:**
- Max changes per element: **0**
- Elements that never changed: **32,768** (all elements!)
- Mask at t=0 equals mask at t=1403: **TRUE**
- Percentage different: **0.0000%**

### What This Means

The dual-mask implementation generates different masks for each timestep (as intended), but they all turn out to be **exactly the same**! This explains several things:

1. **Why performance is so bad (PPL = 276.85):**
   - The masks are identical to each other
   - BUT they might be different from what standard SparseSSM would choose
   - The per-timestep importance calculation doesn't actually lead to different pruning decisions
   - All the computational overhead of dynamic masking for no benefit

2. **Why the GIF is boring:**
   - Nothing changes across 1404 frames
   - All frames look identical
   - Confirms masks are truly the same

3. **Why "Max changes: 0":**
   - The algorithm creates separate masks
   - But the actual pruning decisions (which K elements to prune) are identical
   - Different computation, same result

## Hypothesis: Why Are Masks Identical?

### Possible Explanations:

1. **Importance scores scale together:**
   - Even though `scaler[t]` differs per timestep
   - The product `W² * scaler[t]` might preserve relative ordering
   - If ordering is preserved, topK returns same indices

2. **Calibration data is consistent:**
   - Hidden state activations might be similar across timesteps
   - Leads to similar importance scores
   - Results in identical pruning decisions

3. **Implementation issue:**
   - Possible bug where importance is not actually varying per timestep
   - Check: Is `scaler[t]` actually different for each t?

## How to Verify

```python
# Check if scaler differs per timestep
import torch
scaler = torch.load("scaler.pt")  # If saved
print(f"Scaler shape: {scaler.shape}")  # Should be (L, D, N)
print(f"Scaler[0] == Scaler[1403]: {torch.equal(scaler[0], scaler[1403])}")
```

## Script Usage

To regenerate or generate for other layers:

```bash
# Basic usage
python visualize_all_timestep_masks.py experiments/dual_mask_50_fixed/.../dual_masks/layerXX/dual_masks/

# With custom FPS
python visualize_all_timestep_masks.py path/to/masks/ --fps 20

# With more snapshots in grid
python visualize_all_timestep_masks.py path/to/masks/ --snapshots 30
```

## Other Existing GIFs

Found one previous GIF from different experiment:
```
experiments/timestep_full_resolution/2025-11-01_17-19-51/timestep_analysis/layer00/timestep_masks/mask_evolution_animation.gif
```

This might show actual variation if from a different pruning method.

## Conclusion

The GIF has been successfully generated, but it reveals a critical issue: **all dual-masks are identical**. This likely explains the poor performance:

- Computational overhead of sequential processing
- No benefit from per-timestep adaptation
- Masks might still differ from standard SparseSSM's voting-based mask
- Worst of both worlds: slow + suboptimal mask

### Recommendation

Should investigate why masks are identical:
1. Check if `scaler[t]` varies across timesteps
2. Compare dual-mask's final mask to standard SparseSSM's mask
3. Understand if identical masks are expected or a bug

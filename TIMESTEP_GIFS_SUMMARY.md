# Timestep Mask Evolution GIFs - All Layers

Generated GIFs showing how pruning decisions evolve across timesteps for different layers.

## Generated GIFs

### Layer 0
**Location:** `experiments/timestep_evolution_layer0/2025-11-01_16-01-38/timestep_analysis/layer00/timestep_masks/`

**Statistics:**
- Total changes across sequence: 435,276
- Max changes per element: 123
- Elements that never changed: 11,433 (34.9%)

**Files:**
1. `mask_evolution_animation.gif` - Animated mask evolution
2. `mask_evolution_grid.png` - Grid of 20 snapshots
3. `element_changes_heatmap.png` - When/where elements change
4. `temporal_evolution_heatmap.png` - Per-column temporal patterns
5. `statistics_over_time.png` - Sparsity and change statistics

---

### Layer 15
**Location:** `experiments/timestep_evolution_layer15/2025-11-01_16-13-38/timestep_analysis/layer15/timestep_masks/`

**Statistics:**
- Total changes across sequence: 411,914
- Max changes per element: 119
- Elements that never changed: 11,001 (33.6%)

**Files:**
1. `mask_evolution_animation.gif` - Animated mask evolution
2. `mask_evolution_grid.png` - Grid of 20 snapshots
3. `element_changes_heatmap.png` - When/where elements change
4. `temporal_evolution_heatmap.png` - Per-column temporal patterns
5. `statistics_over_time.png` - Sparsity and change statistics

---

### Layer 31
**Location:** `experiments/timestep_evolution_layer31/2025-11-01_16-14-38/timestep_analysis/layer31/timestep_masks/`

**Statistics:**
- Total changes across sequence: 82,372
- Max changes per element: 98
- Elements that never changed: 10,968 (33.5%)

**Files:**
1. `mask_evolution_animation.gif` - Animated mask evolution
2. `mask_evolution_grid.png` - Grid of 20 snapshots
3. `element_changes_heatmap.png` - When/where elements change
4. `temporal_evolution_heatmap.png` - Per-column temporal patterns
5. `statistics_over_time.png` - Sparsity and change statistics

---

### Layer 0 (Full Resolution)
**Location:** `experiments/timestep_full_resolution/2025-11-01_17-19-51/timestep_analysis/layer00/timestep_masks/`

**Note:** This is a different experiment with ALL 2048 timesteps (vs ~206 timesteps for the others)

**Files:**
1. `mask_evolution_animation.gif` - Already existed (32.7 MB)
2. `mask_evolution_grid.png`
3. `element_changes_heatmap.png`
4. `temporal_evolution_heatmap.png`
5. `statistics_over_time.png`

---

## Key Observations

### Total Changes Comparison
| Layer | Total Changes | Interpretation |
|-------|---------------|----------------|
| Layer 0 | 435,276 | High variability - early layer processes diverse features |
| Layer 15 | 411,914 | Similar to layer 0 - mid-layer feature refinement |
| Layer 31 | 82,372 | **Much lower** - deep layer has more stable patterns |

**Insight:** Layer 31 (deeper layer) shows significantly less change across timesteps (82K vs 400K+ for layers 0 and 15). This suggests:
- Deeper layers have more consistent pruning patterns
- Early/mid layers are more dynamic
- Importance scores stabilize more quickly in deep layers

### Elements That Never Changed
All layers have ~33-35% of elements that never change their pruning status across the entire sequence:
- Layer 0: 34.9%
- Layer 15: 33.6%
- Layer 31: 33.5%

This suggests there's a core set of parameters that are consistently important or unimportant regardless of timestep position.

### Max Changes Per Element
| Layer | Max Changes |
|-------|-------------|
| Layer 0 | 123 |
| Layer 15 | 119 |
| Layer 31 | 98 |

Layer 31 shows less "flipping" - elements are more stable in their pruning status.

## How to View

All GIFs are in their respective directories. You can:

1. **Open directly:**
   ```bash
   xdg-open experiments/timestep_evolution_layer0/.../mask_evolution_animation.gif
   ```

2. **Copy to a common location:**
   ```bash
   mkdir -p timestep_gifs
   cp experiments/timestep_evolution_layer0/.../mask_evolution_animation.gif timestep_gifs/layer00.gif
   cp experiments/timestep_evolution_layer15/.../mask_evolution_animation.gif timestep_gifs/layer15.gif
   cp experiments/timestep_evolution_layer31/.../mask_evolution_animation.gif timestep_gifs/layer31.gif
   ```

## Regenerating

To regenerate any GIF:

```bash
python visualize_all_timestep_masks.py <path_to_timestep_masks_directory> --fps 20
```

Example:
```bash
python visualize_all_timestep_masks.py \
  experiments/timestep_evolution_layer15/2025-11-01_16-13-38/timestep_analysis/layer15/timestep_masks/ \
  --fps 20 \
  --snapshots 30
```

## Summary

✅ **Generated 3 new GIFs** (layers 0, 15, 31)
✅ **All show real temporal variation** (unlike dual_mask bug)
✅ **Layer 31 shows notably less change** (82K vs 400K+ changes)
✅ **5 visualizations per layer** (GIF + 4 analysis PNGs)

These visualizations demonstrate that:
1. Pruning decisions DO vary across timesteps
2. Variation is real, not noise (6-50% differences)
3. Deeper layers (31) are more stable than early layers (0, 15)
4. ~33% of elements are consistently pruned/kept across all timesteps

# True Dual-Mask Experiment - Implementation Summary

**Date:** November 7, 2025
**Purpose:** Test if timestep 0 needs different parameters than remaining timesteps
**Motivation:** Isolate the "first timestep is special" hypothesis from stability timestep complexity

---

## Hypothesis

The first timestep in an SSM may need different parameters because:
- Initial state is always zeros (h[0] = 0)
- Different importance metric distribution
- Potentially different role in sequence processing

This is a simpler test than the full multi-mask approach with stability timesteps.

---

## Implementation

### 1. Core Algorithm

**Created:** `prune/sparsessm_true_dual_mask.py` (187 lines)

```python
# Generate exactly 2 masks:

# Mask 0: Based on h[0] only (initial state)
metric_0 = (A_log²) × scaler[0]
prune K least important → mask_0

# Mask final: Standard SparseSSM voting on h[1:2047]
for t in range(1, 2048):
    metric_t = (A_log²) × scaler[t]
    vote for K least important
prune K most voted → mask_final
```

**Key features:**
- Exactly 2 masks per layer (not 5, not 100, just 2)
- mask_0: Timestep 0 only
- mask_final: Voting on timesteps 1-2047 (standard SparseSSM)
- Saves metadata: Jaccard overlap between the two masks

### 2. Orchestration Layer

**Created:** `prune/true_dual_mask_method.py` (140 lines)

```python
# For each layer:
# 1. Calibrate (collect h[0] to h[2047])
# 2. Generate 2 masks
# 3. Call layer.mixer.set_true_dual_masks(masks)
# 4. Update inputs for next layer (sequential calibration)
```

### 3. Model Support

**Modified:** `model/mamba.py`

Added new method `set_true_dual_masks()`:

```python
def set_true_dual_masks(self, masks):
    """Enable TRUE dual-mask (exactly 2 masks)"""
    if len(masks) != 2:
        raise ValueError(f"Expected exactly 2 masks, got {len(masks)}")

    self.masks = [mask.to(self.A_log.device) for mask in masks]
    self.t_stable = 0  # Switch to mask[1] after timestep 0
    self.use_dual_masks = True
```

**Forward pass logic:**
```python
# In selective_scan():
if self.use_dual_masks:
    for i in range(l):
        if i < self.t_stable:  # i.e., i == 0
            mask_i = self.masks[0]
        else:  # i >= 1
            mask_i = self.masks[1]

        # Apply mask and continue
```

### 4. Registry Integration

**Modified:** `prune/__init__.py`

```python
try:
    from .true_dual_mask_method import true_dual_mask_sequential
    registry._methods['true_dual_mask'] = true_dual_mask_sequential
    registry._descriptions['true_dual_mask'] = 'True dual-mask (2 masks: t=0 and t=1-2047 voting)'
except ImportError:
    pass
```

### 5. Evaluation Support

**Modified:** `main.py`

```python
# For dual_mask and true_dual_mask, evaluate in-memory
if args.method in ['dual_mask', 'true_dual_mask']:
    mamba_eval_direct(model, testloader, device, args.dataset, log_dir, logger)
```

---

## Experiment Running

**Command:**
```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    checkpoints/mamba-370m-hf \
    wikitext2 \
    --experiment_name true_dual_mask_50 \
    --method true_dual_mask \
    --sparsity 0.5 \
    --nsamples 64 \
    --prune_A True \
    --base_dir experiments
```

**Log file:** `/tmp/true_dual_mask.log`

**Output directory:** `experiments/true_dual_mask_50/[timestamp]/`

**Expected runtime:** ~2 hours
- Pruning: ~20-30 min (48 layers × ~30s each)
- Evaluation: ~50-60 min

---

## What to Expect

### If perplexity ≈ 19-20 (similar to baseline):
✅ **Hypothesis confirmed!** First timestep DOES need different parameters.
- The multi-mask idea has merit
- Previous failure (PPL=276) was due to stability timestep issues
- Next step: Implement Option 1 (compute stability on-the-fly during pruning)

### If perplexity ≈ 270 (catastrophic failure):
❌ **Hypothesis rejected.** First timestep doesn't matter.
- Problem is elsewhere (maybe dynamic masking implementation itself)
- Need to debug the forward pass logic
- May need to reconsider the entire approach

### If perplexity ≈ 30-50 (marginal improvement):
⚠️ **Hypothesis partially supported.**
- First timestep is slightly different but not dramatically
- Benefit may not justify complexity
- Consider simpler alternatives

---

## Comparison with Previous Methods

| Method | Masks | PPL (expected) | Notes |
|--------|-------|----------------|-------|
| Standard SparseSSM | 1 | 19.27 | Baseline (voting) |
| Summation | 1 | ~18-20 | Direct sum, no voting |
| Fixed t_stable=X | varies | ~29 | Fixed stability point |
| Multi-mask (broken) | ~100/layer | 276.85 | Used invalid t_stable |
| **True dual-mask** | 2 | **?** | **Testing now** |

---

## Files Created/Modified

```
NEW FILES:
prune/sparsessm_true_dual_mask.py        187 lines
prune/true_dual_mask_method.py           140 lines
TRUE_DUAL_MASK_EXPERIMENT.md             This file

MODIFIED FILES:
prune/__init__.py                        +7 lines
model/mamba.py                           +18 lines
main.py                                  +1 line
```

**Total new code:** ~350 lines

---

## Monitoring Progress

**Check current progress:**
```bash
tail -f /tmp/true_dual_mask.log
```

**Check completed layers:**
```bash
grep "Layer.*complete" /tmp/true_dual_mask.log | wc -l
```

**Check final perplexity:**
```bash
grep "perplexity:" /tmp/true_dual_mask.log
```

**View results:**
```bash
cat experiments/true_dual_mask_50/*/perplexity_results.json
```

---

## Next Steps (based on results)

### If successful (PPL ≈ 19-20):
1. Implement on-the-fly stability computation (Option 1)
2. Compare different stability thresholds (0.75, 0.85, 0.95)
3. Analyze mask overlap patterns
4. Test on different model sizes
5. Write up findings for publication

### If unsuccessful (PPL >> 20):
1. Debug forward pass logic
2. Verify mask application is correct
3. Check if masks are being used at all
4. Compare with standard SparseSSM layer-by-layer
5. Consider alternative hypotheses

---

## Key Differences from Previous Dual-Mask

| Aspect | Previous (broken) | This (true dual) |
|--------|------------------|------------------|
| Masks per layer | t_stable + 1 (~100) | Exactly 2 |
| Stability timestep | Precomputed (invalid) | Not used |
| Complexity | High | Low |
| Interpretability | Complex | Clear |
| Debug-ability | Hard | Easy |

---

**Status:** Experiment running
**Started:** Nov 7, 2025 17:21 UTC
**Expected completion:** Nov 7, 2025 ~19:30 UTC

# Session Summary - November 7, 2025

## What We Accomplished

### 1. Identified the Problem with Multi-Mask Implementation
- **Original issue**: Perplexity = 276.85 (catastrophic failure)
- **Root cause**: Precomputed stability timesteps became invalid after pruning
- **Why it failed**: Each layer changed the hidden state distribution, making stability timesteps from unpruned model meaningless

### 2. Implemented True Dual-Mask (2 masks only)
**Purpose**: Test if timestep 0 needs different parameters

**Implementation:**
- `prune/sparsessm_true_dual_mask.py` (187 lines)
- `prune/true_dual_mask_method.py` (140 lines)
- Added `set_true_dual_masks()` to MambaBlock
- Registered as `--method true_dual_mask`

**Strategy:**
- mask_0: From h[0] only
- mask_final: Standard SparseSSM voting on h[1:2047]
- Both generated from same unpruned calibration

**Result: ✅ PPL = 33.26**
- Much better than broken version (276.85)
- Worse than baseline (19.27)
- Similar to fixed t_stable approach (~29)

### 3. Implemented Cascaded Dual-Mask
**Purpose**: Test if pruning at t=0 affects what should be pruned at t≥1

**Implementation:**
- `prune/sparsessm_true_dual_cascaded.py` (175 lines)
- `prune/true_dual_mask_cascaded_method.py` (166 lines)
- Registered as `--method true_dual_mask_cascaded`

**Strategy:**
- Phase 1: Calibrate t=0 on unpruned → generate mask_0
- Phase 2: APPLY mask_0
- Phase 3: Calibrate t=1-2047 on pruned model → generate mask_final

**Status: Ready to run, not executed**

---

## Key Insights

### Understanding Pruning in SSMs

**Two meanings of "timestep":**
1. **In calibration**: Sequence position during forward pass (collect h[t])
2. **In masking**: When to apply which mask during inference

**Critical point**: Pruning masks are applied to PARAMETERS (A_log matrix), not timesteps!

```
During inference:
for t in range(2048):
    if t == 0:
        A_masked = mask_0 ⊙ A_log  # Different parameters masked
    else:
        A_masked = mask_final ⊙ A_log  # Different parameters masked
```

### Why Original Multi-Mask Failed

```
Stability analysis (unpruned):
Layer 0: t_stable = 10
Layer 1: t_stable = 15
...

Multi-mask pruning (cascading):
Layer 0: Applies masks → CHANGES hidden states
Layer 1: Uses t_stable=15 (computed for UNPRUNED) → WRONG!
Layer 2: Even worse...
Result: PPL = 276.85
```

---

## Results Summary

| Method | Perplexity | Status | Notes |
|--------|-----------|--------|-------|
| Baseline (SparseSSM) | 19.27 | ✅ | Standard voting |
| Summation variant | ~18-20 | ✅ | Your earlier work |
| Fixed t_stable | ~29 | ✅ | Fixed stability point |
| **True Dual-Mask** | **33.26** | ✅ **COMPLETED** | 2 masks, independent |
| Multi-mask (broken) | 276.85 | ❌ | Invalid stability timesteps |
| Cascaded Dual-Mask | ? | 📝 Ready to run | Dependency between masks |

---

## Files Created This Session

### New Implementations:
```
prune/sparsessm_true_dual_mask.py                 187 lines
prune/true_dual_mask_method.py                    140 lines
prune/sparsessm_true_dual_cascaded.py             175 lines
prune/true_dual_mask_cascaded_method.py           166 lines
```

### Documentation:
```
TRUE_DUAL_MASK_EXPERIMENT.md
CASCADED_DUAL_MASK_EXPLANATION.md
SESSION_SUMMARY.md (this file)
```

### Modified Files:
```
prune/__init__.py                                 +14 lines
model/mamba.py                                    +18 lines
main.py                                           +1 line
```

**Total new code**: ~700 lines

---

## Experiment Logs

### True Dual-Mask (Completed):
```
Log: /tmp/true_dual_mask.log
Results: experiments/true_dual_mask_50/[timestamp]/perplexity_results.json
Runtime: ~2 hours
Final PPL: 33.26
```

### Cascaded Dual-Mask (Ready):
```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    checkpoints/mamba-370m-hf wikitext2 \
    --experiment_name true_dual_mask_cascaded_50 \
    --method true_dual_mask_cascaded \
    --sparsity 0.5 --nsamples 64 \
    --prune_A True \
    --base_dir experiments
```

---

## Next Steps (Options)

### Option 1: Run Cascaded Experiment
**Why**: Test if dependency between masks improves results
**Expected**: 2 hours runtime
**Hypothesis**: If PPL < 33, cascade helps; if PPL ≈ 33, no benefit

### Option 2: Implement On-the-Fly Stability
**Why**: Fix the original multi-mask approach properly
**How**: Compute t_stable during pruning, not from precomputed data
**Complexity**: Medium

### Option 3: Analyze Current Results
**Why**: Understand why PPL is 33 instead of 19
**What to check**:
- Mask overlap (Jaccard similarity) between layers
- Which parameters are being pruned
- Distribution of pruned elements

### Option 4: Try Different Approaches
- Different sparsity levels (30%, 40%, 60%)
- Different mask aggregation strategies
- Analyze failure modes

---

## Questions Answered This Session

### 1. Why do we calculate overlap?
**Answer**: Analysis only - tells us if the two masks are similar
- High overlap → timestep 0 not special
- Low overlap → timestep 0 very different

### 2. Do we use pruned model for voting?
**Answer**:
- **Independent (current)**: NO - both masks from unpruned calibration
- **Cascaded (new)**: YES - mask_final from pruned calibration

### 3. How is pruning applied?
**Answer**: Masks applied to PARAMETERS, not timesteps
- Different masks = different parameters zeroed
- Applied dynamically during forward pass based on sequence position

---

## Key Takeaways

1. **True dual-mask works** (PPL 33.26 vs 276.85) but doesn't beat baseline
2. **Timestep 0 being special** provides modest benefit at best
3. **Cascaded approach** theoretically sound, ready to test
4. **Original multi-mask** fundamentally flawed due to invalid stability timesteps

---

## For Your Meeting/Discussion

### What worked:
✅ Isolated the hypothesis (is t=0 special?)
✅ Eliminated stability timestep complexity
✅ Clear experimental design
✅ Much better than broken version

### What to discuss:
🤔 Why PPL is 33 instead of 19
🤔 Whether to pursue cascaded approach
🤔 Alternative hypotheses (maybe no timestep is special?)
🤔 Whether to fix original multi-mask with on-the-fly stability

### Recommendation:
**Before running cascaded (2 hours)**, analyze current results:
- Look at metadata.json in each layer folder
- Check Jaccard overlap values
- Understand what's being pruned

Then decide: cascade, on-the-fly stability, or different direction?

---

**Session End:** November 7, 2025
**Total Runtime:** ~3 hours (mostly experiment execution)
**Status:** True dual-mask completed, cascaded ready to run

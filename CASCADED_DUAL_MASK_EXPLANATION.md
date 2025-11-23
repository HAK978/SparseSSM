# Cascaded vs Independent Dual-Mask Pruning

**Date:** November 7, 2025
**Status:** Cascaded implementation ready, not yet run

---

## Results So Far

| Method | Perplexity | Notes |
|--------|-----------|-------|
| Baseline (SparseSSM) | 19.27 | Standard voting |
| Fixed t_stable | ~29 | Using precomputed stability |
| **True Dual-Mask** | **33.26** | ✅ **JUST COMPLETED** |
| Multi-mask (broken) | 276.85 | Invalid stability timesteps |
| True Dual-Mask Cascaded | ? | Ready to run |

---

## Two Approaches Explained

### **Approach 1: Independent Voting (COMPLETED - PPL: 33.26)**

```python
# Step 1: Run ENTIRE forward pass on UNPRUNED model
for t in range(2048):
    h[t] = SSM(A_log_unpruned, x[t])

# Step 2: Generate masks from SAME hidden states
mask_0 = prune_based_on(h[0])
mask_final = vote_based_on(h[1:2047])  # All from unpruned model

# Step 3: Apply during inference
if timestep == 0:
    use mask_0
else:
    use mask_final
```

**Pros:**
- Simple, one calibration pass
- Both masks independent
- Fast

**Cons:**
- mask_final doesn't account for mask_0's effect
- Assumes pruning at t=0 doesn't affect what should be pruned at t≥1

---

### **Approach 2: Cascaded (IMPLEMENTED, NOT RUN)**

```python
# Step 1: Calibrate t=0 on UNPRUNED model
h[0] = SSM(A_log_unpruned, x[0])

# Step 2: Generate mask_0
mask_0 = prune_based_on(h[0])

# Step 3: APPLY mask_0 immediately
layer.set_mask(mask_0)

# Step 4: Calibrate t=1-2047 on model WITH mask_0
for t in range(1, 2048):
    h[t] = SSM(A_log_with_mask0, x[t])  # Using pruned model!

# Step 5: Generate mask_final from PRUNED model's hidden states
mask_final = vote_based_on(h[1:2047])  # These h[t] saw mask_0 applied

# Step 6: Apply during inference
if timestep == 0:
    use mask_0
else:
    use mask_final
```

**Pros:**
- mask_final accounts for mask_0's effect
- More realistic: mask_final sees what the pruned model actually produces
- Tests if pruning at t=0 changes what should be pruned at t≥1

**Cons:**
- Two calibration passes (slower)
- More complex
- Creates dependency: mask_final depends on mask_0

---

## Why Cascaded Might Be Better

### **Hypothesis:**

When you prune at t=0, the hidden states at t≥1 **change**. The importance of parameters at t≥1 should be computed based on these NEW hidden states, not the old ones from the unpruned model.

### **Concrete Example:**

```
Unpruned model at t=1:
  h[1] = [0.5, 0.8, 0.3, ...]  ← Based on unpruned t=0
  → Parameter A[42] looks important

Pruned model at t=1 (with mask_0):
  h[1] = [0.2, 0.9, 0.7, ...]  ← Different! Based on pruned t=0
  → Parameter A[42] now looks unimportant
```

If the above is true, then:
- **Independent voting:** Would keep A[42] (looked important in unpruned)
- **Cascaded:** Would prune A[42] (looks unimportant in pruned reality)

---

## Expected Outcomes

### **If Cascaded PPL ≈ 20-25 (better than independent 33.26):**
✅ **Cascade hypothesis confirmed!**
- Pruning at t=0 DOES affect what should be pruned at t≥1
- The dependency is important
- We should use cascaded approach

### **If Cascaded PPL ≈ 33 (same as independent):**
⚠️ **No benefit from cascade**
- The dependency doesn't matter much
- Independent voting is fine (and faster)
- Both approaches are similar

### **If Cascaded PPL > 33 (worse than independent):**
❌ **Cascade hurts performance**
- Creating dependency makes things worse
- Stick with independent voting
- May indicate overfitting to mask_0

---

## Implementation Details

### Files Created:

```
prune/sparsessm_true_dual_cascaded.py          175 lines
prune/true_dual_mask_cascaded_method.py        166 lines
```

### Key Differences in Code:

**Independent (current):**
```python
# Single calibration loop
for batch in calibration_data:
    layer(batch)  # Unpruned
    collect h[0:2047]

# Generate both masks
mask_0 = from h[0]
mask_final = vote h[1:2047]
```

**Cascaded (new):**
```python
# First calibration: t=0 only
for batch in calibration_data:
    layer(batch)  # Unpruned
    collect h[0] only

# Generate and APPLY mask_0
mask_0 = from h[0]
layer.set_mask(mask_0)

# Second calibration: t=1-2047 with mask_0
for batch in calibration_data:
    layer(batch)  # Pruned with mask_0!
    collect h[1:2047] only

# Generate mask_final
mask_final = vote h[1:2047]
```

---

## To Run Cascaded Experiment:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    checkpoints/mamba-370m-hf \
    wikitext2 \
    --experiment_name true_dual_mask_cascaded_50 \
    --method true_dual_mask_cascaded \
    --sparsity 0.5 \
    --nsamples 64 \
    --prune_A True \
    --base_dir experiments \
    2>&1 | tee /tmp/true_dual_mask_cascaded.log
```

**Expected runtime:** ~2 hours (similar to independent)

---

## Comparison Table

| Aspect | Independent | Cascaded |
|--------|------------|----------|
| Calibration passes | 1 | 2 |
| mask_0 generation | From unpruned h[0] | From unpruned h[0] |
| mask_final generation | From unpruned h[1:2047] | From **pruned** h[1:2047] |
| Dependency | None | mask_final depends on mask_0 |
| Runtime | ~2 hours | ~2-2.5 hours |
| Complexity | Simple | Moderate |
| **Result** | **PPL: 33.26** | **TBD** |

---

## Next Steps

**Option A: Run cascaded now**
- See if accounting for mask_0 helps
- Compare 33.26 vs cascaded result
- Takes ~2 hours

**Option B: Analyze current results first**
- Look at mask overlap (Jaccard similarity)
- Check which parameters were pruned
- Understand why PPL is 33 instead of 19
- Then decide on cascaded

**Option C: Try other approaches**
- Different sparsity levels
- Different mask generation strategies
- Analyze why timestep 0 doesn't seem special

---

**Status:** Ready to run whenever you decide!

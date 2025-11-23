# Critical Bug in Dual-Mask Implementation

## Summary

**The dual-mask method does NOT pass hidden states to calibration, causing all masks to be identical.**

## The Bug

### Location: `prune/dual_mask_method.py:96-97`

**Current (WRONG) code:**
```python
for batch_idx in range(args.nsamples):
    ssm_dual.add_batch(inps[batch_idx])  # ❌ Passing input embeddings!
```

**Should be (like standard SparseSSM):**
```python
for batch_idx in range(args.nsamples):
    layer(inps[batch_idx].unsqueeze(0))  # Forward pass
    act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)  # Get hidden states
    ssm_dual.add_batch(act.unsqueeze(0))  # ✅ Pass hidden states
    layer.mixer.h = []  # Clear
```

## What's Happening

### Current Broken Behavior:

1. **Input data shape:** `inps[batch_idx]` has shape `(L=2048, D=1024)`
   - These are the **input embeddings**, not SSM hidden states!

2. **In `add_batch()`:** (line 64 of `sparsessm_dual_mask.py`)
   ```python
   self.scaler += torch.sum(inp[0] ** 2, dim=0)
   ```
   - `inp[0]` takes the first timestep of input embeddings
   - `dim=0` sums over... nothing useful
   - Results in scaler being populated with input embedding statistics

3. **Result:**
   - `scaler[t]` is identical for all timesteps
   - No per-timestep variation in importance scores
   - All masks end up identical

### Correct Behavior (Standard SparseSSM):

1. **Forward pass:** `layer(inps[batch_idx].unsqueeze(0))`
   - Actually runs the layer
   - SSM computes hidden states at each timestep

2. **Extract hidden states:**
   ```python
   act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
   ```
   - `layer.mixer.h` contains hidden states for each timestep
   - Shape: `(1, L=2048, D=2048, N=16)` after unsqueeze

3. **Pass to calibration:**
   ```python
   ssm.add_batch(act.unsqueeze(0))
   ```
   - Now `inp[0]` in `add_batch()` has shape `(L, D, N)`
   - `torch.sum(inp[0] ** 2, dim=0)` sums over L timesteps
   - Accumulates to `scaler` of shape `(L, D, N)` ✓

## Evidence

### 1. All Masks Are Identical

Verified for layer 1 (1404 masks):
```
t=0 vs t=100: Equal=True, Differences=0
t=0 vs t=500: Equal=True, Differences=0
t=0 vs t=1000: Equal=True, Differences=0
t=0 vs t=1403: Equal=True, Differences=0
```

### 2. Visualization Confirms

Generated GIF shows zero changes:
- Max changes per element: **0**
- Elements that never changed: **32,768** (all elements)
- Total changes across 1404 timesteps: **0**

### 3. Code Comparison

**Standard SparseSSM** (`sparsessm.py:245-249`):
```python
for j in range(args.nsamples):
    outs[j] = layer(inps[j].unsqueeze(0))  # ✓ Forward pass
    act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)  # ✓ Get hidden states
    ssm.add_batch(act.unsqueeze(0))  # ✓ Pass hidden states
    layer.mixer.h = []  # ✓ Clear
```

**Dual-mask** (`dual_mask_method.py:96-97`):
```python
for batch_idx in range(args.nsamples):
    ssm_dual.add_batch(inps[batch_idx])  # ❌ WRONG! No forward pass, no hidden states
```

## Impact

### Why Performance is So Bad (PPL = 276.85 vs 19.27)

1. **No SSM-specific importance scores:**
   - Using input embedding statistics instead of SSM hidden states
   - Pruning decisions not based on actual SSM behavior

2. **All masks identical:**
   - No benefit from per-timestep adaptation
   - Entire dual-mask mechanism is ineffective

3. **Still different from standard SparseSSM:**
   - Even though all dual-masks are identical to each other
   - They're likely different from what standard SparseSSM would choose
   - Standard SparseSSM uses actual hidden states

4. **Computational overhead:**
   - Sequential forward pass (not vectorized)
   - Dynamic masking at each timestep
   - All for masks that are identical!

## The Fix

### Required Changes to `prune/dual_mask_method.py`

**Replace lines 93-102:**

```python
# Calibration phase
logger.info(f"  Calibrating on {args.nsamples} samples...")
t0_calib = perf_counter()

for batch_idx in range(args.nsamples):
    ssm_dual.add_batch(inps[batch_idx])  # ❌ WRONG

t1_calib = perf_counter()
calib_time = t1_calib - t0_calib
timings["total_calib_s"] += calib_time
logger.info(f"  Calibration time: {calib_time:.2f}s")
```

**With:**

```python
# Calibration phase
logger.info(f"  Calibrating on {args.nsamples} samples...")
t0_calib = perf_counter()

outs = torch.zeros_like(inps)  # Storage for outputs

for batch_idx in range(args.nsamples):
    # Forward pass through layer
    outs[batch_idx] = layer(inps[batch_idx].unsqueeze(0)).squeeze(0)

    # Extract hidden states (shape: L, D, N after squeeze)
    act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)  # (1, L, D, N)

    # Pass hidden states to calibration
    ssm_dual.add_batch(act.unsqueeze(0))  # (1, 1, L, D, N) -> takes [0] -> (L, D, N)

    # Clear hidden states
    layer.mixer.h = []

t1_calib = perf_counter()
calib_time = t1_calib - t0_calib
timings["total_calib_s"] += calib_time
logger.info(f"  Calibration time: {calib_time:.2f}s")
```

**Note:** Also need to use `outs` for next layer's input, not `inps`.

## Expected Behavior After Fix

1. **Masks should differ across timesteps:**
   - Early timesteps: Different importance patterns
   - Later timesteps: Converging patterns
   - At t_stable: Should match or be very similar

2. **Performance might improve:**
   - Still unclear if dual-mask is fundamentally sound
   - But at least it will be testing the actual hypothesis

3. **GIF will show variation:**
   - Should see masks changing across timesteps
   - Convergence to stable mask
   - Visual confirmation the method works as intended

## Why This Wasn't Caught

1. **No errors thrown:**
   - Code runs without crashing
   - Shapes accidentally compatible (though wrong)

2. **Masks still generated:**
   - Algorithm produces valid masks
   - Just based on wrong input data

3. **No intermediate validation:**
   - No check that scaler varies per timestep
   - No sanity check that masks differ

4. **Copy-paste error:**
   - Likely simplified calibration code
   - Forgot to add forward pass and hidden state extraction

## Recommendations

1. **Fix the bug** using the code above
2. **Re-run experiment** to see true dual-mask behavior
3. **Add validation:**
   - Check that scaler[0] ≠ scaler[t_stable]
   - Check that at least some masks differ
   - Log statistics about mask variation
4. **Compare results:**
   - May still be worse than baseline
   - But will test the actual hypothesis

## Files Affected

- **Bug location:** `prune/dual_mask_method.py:93-102`
- **Reference (correct):** `prune/sparsessm.py:245-249`
- **Also affects:** Lines 136-150 (need to use `outs` for next layer)

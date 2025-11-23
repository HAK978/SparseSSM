# Cascaded Dual-Mask: Voting Fix

## Problem Discovered

The previous cascaded implementation did NOT use the original SparseSSM voting algorithm for generating mask_final. Instead, it used simple averaging, which is a different (and possibly worse) approach.

## What Was Wrong (Previous Cascaded Implementation)

**Mask final generation (INCORRECT):**
```python
# Average h[t]² across all timesteps 1-2047
scaler_rest = h_rest_sum / (nsamples * (L - 1))
metric_rest = (A_log²) * scaler_rest

# Select K least important based on average
_, idx_rest = metric_rest.topk(K, largest=False)
```

This averages importance across timesteps and selects the K parameters with lowest average importance.

## What We Fixed (New Cascaded Implementation)

**Mask final generation (CORRECT - Original SparseSSM Voting):**
```python
# For each timestep, find K least important parameters
counts = torch.zeros(num_elements)

for t in range(1, L):  # For each timestep 1-2047
    metric_t = (A_log²) * scaler[t]
    _, idx_t = metric_t.topk(K, largest=False)
    counts[idx_t] += 1  # Vote for these parameters

# Prune K parameters with MOST votes
_, idx_final = counts.topk(K, largest=True)
```

Each timestep independently votes for which K parameters should be pruned, then we prune the K parameters that received the most votes.

## Key Differences

| Aspect | Averaging (Wrong) | Voting (Correct) |
|--------|------------------|------------------|
| Per-timestep selection | No | Yes - each timestep selects K |
| Aggregation | Average importance | Count votes |
| Final selection | K lowest average | K most voted |
| Matches SparseSSM | No | Yes |

## Why This Matters

**Voting vs Averaging:**

- **Averaging**: A parameter with medium importance across all timesteps might be selected
- **Voting**: A parameter must be in the "bottom K" at many timesteps to be selected

Example: Suppose parameter X has these importance ranks across 3 timesteps:
- t=1: rank 100/32768 (not in bottom 16384)
- t=2: rank 200/32768 (not in bottom 16384)
- t=3: rank 150/32768 (not in bottom 16384)

**Averaging**: X has average rank ~150, might be selected if average is in bottom 16384

**Voting**: X receives 0 votes (never in bottom 16384), will NOT be selected

## Changes Made to Code

### `prune/sparsessm_true_dual_cascaded.py`

1. **Storage structure changed:**
   ```python
   # OLD: Sum across timesteps
   self.h_rest_sum = torch.zeros((D, N))

   # NEW: Keep each timestep separate
   self.scaler = torch.zeros((L, D, N))
   ```

2. **Accumulation changed:**
   ```python
   # OLD: Sum everything
   self.h_rest_sum += (h_rest ** 2).sum(dim=0)

   # NEW: Keep timesteps separate
   self.scaler[1:] += h_rest ** 2
   ```

3. **Mask generation changed:**
   ```python
   # OLD: Average and select
   scaler_rest = self.h_rest_sum / (self.nsamples * (self.L - 1))
   metric_rest = (self.weight ** 2) * scaler_rest
   _, idx_rest = metric_rest.topk(K, largest=False)

   # NEW: Vote and select most voted
   self.scaler /= self.nsamples
   counts = torch.zeros(num_elements)
   for t in range(1, self.L):
       metric_t = (self.weight ** 2) * self.scaler[t]
       _, idx_t = metric_t.topk(K, largest=False)
       counts[idx_t] += 1
   _, idx_final = counts.topk(K, largest=True)
   ```

4. **Metadata updated:**
   ```python
   # OLD: "timesteps_1_to_2047_with_mask0_applied"
   # NEW: "voting_on_timesteps_1_to_2047_with_mask0_applied"
   ```

## Expected Impact

The previous cascaded experiment achieved **PPL = 33.26** (same as independent).

With proper voting, we expect:
- **Different masks** from the previous cascaded run (voting ≠ averaging)
- **Potentially better performance** since voting is the proven SparseSSM algorithm
- **More consistent** with the original SparseSSM methodology

## Experiment Running

**Command:**
```bash
python main.py state-spaces/mamba-130m wikitext2 \
  --experiment_name true_dual_mask_cascaded_voting_50 \
  --method true_dual_mask_cascaded \
  --sparsity 0.5 \
  --nsamples 64
```

**Log:** `/tmp/true_dual_mask_cascaded_voting.log`

**Expected completion:** ~48 minutes (48 layers × ~1 min/layer)

## Summary

We discovered that the cascaded implementation was using **averaging** instead of **voting** for mask_final generation. This has been fixed to use the original SparseSSM voting algorithm. The new experiment is running to see if this improves performance.

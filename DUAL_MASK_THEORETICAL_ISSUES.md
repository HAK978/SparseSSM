# Dual-Mask Method: Theoretical Issues and Solutions

## Critical Issues Identified

### Issue 1: Stability Timesteps Computed on Dense Model

**The Problem:**

Pre-computed stability timesteps are calculated using the **unpruned (dense)** model:

```python
# sparsessm_first_stable.py:160-162
for j in range(args.nsamples):
    outs[j] = layer(inps[j].unsqueeze(0))  # UNPRUNED layer
    act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
    ssm.add_batch(act.unsqueeze(0))
```

But dual-mask **prunes at every timestep**:

```python
# model/mamba.py:462-480
for i in range(l):  # Each timestep
    mask_i = self.masks[i]  # Different mask
    A_masked = torch.where(mask_i, A, -1.0)  # Prune A
    deltaA_i = torch.exp(einsum(delta[:, i:i+1], A_masked, ...))
    x = deltaA_i[:, 0] * x + deltaB_u[:, i]  # State depends on pruned A!
```

**Why This is a Problem:**

1. Stability timestep determined from dense model: e.g., t_stable = 76
2. But with pruning at t=0, hidden states at t=1 are different
3. With pruning at t=0,1, hidden states at t=2 are even more different
4. The actual stability point under pruning might be:
   - Earlier (if pruning accelerates convergence)
   - Later (if pruning disrupts convergence)
   - Never reached (if pruning prevents stabilization)

### Issue 2: Cascading Pruning Changes Importance

**Your Hypothesis (CORRECT):**

```
t=0: Prune with mask_0 → State x_1 changed → Importance for t=1 changed
t=1: Prune with mask_1 (based on dense model) → But importance is now different!
     → State x_2 doubly affected → Importance for t=2 even more different
...
t=x: Where should we stop? The pre-computed t_stable is invalid!
```

**The Cascade:**

```
Dense model sequence:
  h_0 → h_1 → h_2 → ... → h_76 (stable) → h_77 → ... → h_2047

Dual-mask sequence:
  h_0 → h_1' (pruned at t=0, different from h_1)
      → h_2'' (pruned at t=0,1, very different from h_2)
      → ...
      → h_76??? (is this even stable anymore?)
```

**Mathematical Representation:**

Dense model:
```
x_t = A * x_{t-1} + B * u_t
```

Dual-mask:
```
x_1 = A_masked_0 * x_0 + B * u_1
x_2 = A_masked_1 * x_1 + B * u_2  # But x_1 ≠ x_1_dense!
x_3 = A_masked_2 * x_2 + B * u_3  # x_2 even more different!
```

Each mask is computed assuming dense model behavior, but applied to an already-pruned trajectory.

### Issue 3: Self-Invalidating Stability

**Chicken-and-Egg Problem:**

To know when to stop changing masks (reach stability), we need to:
1. Know the stability timestep
2. But stability depends on the sequence of hidden states
3. Hidden states depend on which masks were applied
4. Masks were chosen based on dense model (wrong!)

**Example:**
- Dense model: Stable at t=76 (Jaccard ≥ 0.85)
- Dual-mask at t=76: Jaccard between what and what?
  - Can't compare to dense model (different hidden states)
  - Can't compare to previous pruned timestep (also different masks)

## Solution 1: Dense Model Importance Analysis (PhD Student's Suggestion)

**What to do:**

Run analysis on **dense (unpruned)** model to understand importance WITHOUT the confounding effect of pruning.

### Implementation:

```python
# New method: sparsessm_importance_analysis.py
class SparseSSM_ImportanceAnalysis:
    """
    Analyze importance scores WITHOUT pruning.
    Records which parameters WOULD be pruned at each timestep,
    but never actually applies pruning.
    """

    def analyze(self, sparsity):
        """
        Compute per-timestep importance without modifying weights.

        Returns:
            - Per-timestep importance scores
            - Per-timestep pruning candidates
            - Stability analysis
            - But NO actual pruning
        """
        for t in range(self.L):
            metric_t = (self.weight**2) * self.scaler[t]
            # Record what WOULD be pruned
            # But DON'T modify weights

        # Return analysis, not pruned weights
        return analysis_results
```

**Benefits:**

1. **Baseline understanding:** What does importance look like without interference?
2. **Comparison:** Compare dense vs. pruned importance evolution
3. **Validation:** Check if pre-computed stability makes sense
4. **Insights:** Understand pure temporal dynamics

### What to Analyze:

1. **Per-timestep importance scores:**
   - `scaler[t]` for each t
   - Distribution of importance values
   - Which parameters are consistently important/unimportant

2. **Stability on dense model:**
   - Does Jaccard actually reach 0.85?
   - When does it stabilize?
   - Is stability real or just numerical noise?

3. **Importance correlation:**
   - Correlation between importance at t and t+1
   - How much does importance change per timestep?
   - Are changes meaningful or random fluctuations?

4. **Parameter consistency:**
   - Which parameters would be pruned at every timestep?
   - Which parameters flip in/out frequently?
   - Stable vs. unstable parameters

## Solution 2: Online Stability Detection (For Dual-Mask)

**Idea:** Instead of pre-computing stability on dense model, detect stability DURING pruning.

### Algorithm:

```python
def dual_mask_with_online_stability(model, args, dev, logger, inps):
    """
    Dual-mask but computes stability on-the-fly as pruning happens.
    """

    for i, layer in enumerate(model.layers):
        # 1. Calibration: Run UNPRUNED layer to get hidden states
        for batch in inps:
            outs = layer(batch.unsqueeze(0))
            act = torch.stack(layer.mixer.h, dim=1)
            ssm.add_batch(act.unsqueeze(0))

        # 2. Generate masks iteratively, checking stability after each
        masks = []
        prev_mask = None

        for t in range(MAX_TIMESTEPS):
            # Compute mask at timestep t
            mask_t = compute_mask_at_timestep(ssm, t, sparsity)
            masks.append(mask_t)

            # Check stability
            if prev_mask is not None:
                jaccard = compute_jaccard(mask_t, prev_mask)

                if jaccard >= THRESHOLD:
                    # Reached stability!
                    t_stable = t
                    break

            prev_mask = mask_t

        # 3. Use stable mask for all remaining timesteps
        stable_mask = masks[t_stable]
        for t in range(t_stable + 1, SEQUENCE_LENGTH):
            masks.append(stable_mask)

        # 4. Apply masks
        layer.set_dual_masks(masks, t_stable)
```

**Benefits:**
- Stability computed on actual importance from dense model
- No cascading effect (not re-running with pruning)
- More principled than pre-computed stability

**Limitations:**
- Still based on dense model (not accounting for pruning effects)
- But at least internally consistent

## Solution 3: Iterative Dual-Mask (Advanced)

**Idea:** Compute stability while accounting for pruning effects.

### Algorithm:

```python
def iterative_dual_mask(model, args, dev, logger, inps):
    """
    Iteratively refine masks accounting for pruning effects.
    """

    for i, layer in enumerate(model.layers):
        # Initialize: Use standard SparseSSM mask everywhere
        masks = [compute_standard_mask(layer)] * SEQUENCE_LENGTH
        t_stable = SEQUENCE_LENGTH - 1

        converged = False
        iteration = 0

        while not converged and iteration < MAX_ITERATIONS:
            # 1. Apply current masks
            layer.set_dual_masks(masks, t_stable)

            # 2. Run calibration with PRUNED model
            ssm_new = SparseSSM_DualMask(...)
            for batch in inps:
                outs = layer(batch.unsqueeze(0))  # Uses current masks!
                act = torch.stack(layer.mixer.h, dim=1)
                ssm_new.add_batch(act.unsqueeze(0))

            # 3. Compute new masks based on pruned activations
            new_masks, new_t_stable = ssm_new.compute_masks_with_stability(...)

            # 4. Check convergence
            mask_change = compare_masks(masks, new_masks)
            t_stable_change = abs(new_t_stable - t_stable)

            if mask_change < EPSILON and t_stable_change == 0:
                converged = True

            masks = new_masks
            t_stable = new_t_stable
            iteration += 1

        # Final: Use converged masks
        layer.set_dual_masks(masks, t_stable)
```

**Benefits:**
- Self-consistent: Masks based on pruned model behavior
- Stability computed with pruning effects included
- Theoretically sound

**Limitations:**
- Computationally expensive (multiple iterations)
- May not converge
- Complex to implement

## Recommended Next Steps

### Step 1: Importance Analysis on Dense Model (PRIORITY)

1. **Implement:** `sparsessm_importance_analysis.py`
   - Record importance scores at each timestep
   - Do NOT prune
   - Save full analysis

2. **Run on representative layers:** 0, 15, 31

3. **Analyze:**
   - Does importance actually stabilize?
   - When does it stabilize?
   - How much variation is there?
   - Correlation between timesteps?

4. **Visualize:**
   - Importance heatmaps over time
   - Stability curves
   - Parameter consistency

### Step 2: Fix Dual-Mask Bug First

Before worrying about stability issues, fix the basic bug:
- Dual-mask not using hidden states for calibration
- Currently all masks identical (wrong!)

### Step 3: Re-evaluate After Bug Fix

Once dual-mask actually works:
1. Does it perform better than current terrible results?
2. If still bad, THEN worry about stability computation
3. If decent, maybe stability pre-computation is okay

### Step 4: Compare Approaches

With dense model analysis:
- Compare to pre-computed stability (current approach)
- Compare to online stability detection
- See if differences matter for final performance

## Key Insights

1. **Pre-computed stability is theoretically invalid** for dual-mask
   - Computed on dense model
   - Applied to pruned model
   - Hidden states diverge with each pruning step

2. **But might not matter in practice** if:
   - Pruning effects are small early on
   - Stability is robust to perturbations
   - Final mask dominates (most timesteps after stability)

3. **Current bug is bigger issue:**
   - All masks identical (not using hidden states)
   - Fix this first before worrying about stability computation

4. **Dense model analysis is valuable** regardless:
   - Baseline understanding
   - Comparison point
   - Validation of assumptions

## Conclusion

Your concerns are **theoretically valid** and represent real issues with the dual-mask approach. The PhD student's suggestion to analyze the dense model first is **excellent advice** - it will give you a clean baseline before dealing with the complications of pruning dynamics.

The cascading effect you described is a fundamental problem with the dual-mask approach as currently implemented. Solutions exist but add complexity.

**Immediate priority:** Implement dense model importance analysis to understand temporal dynamics without confounding pruning effects.

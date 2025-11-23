# Dual-Mask Dynamic Pruning: Technical Guide

## Table of Contents
1. [What is A_log and Why is A Diagonal?](#what-is-a_log)
2. [Architecture Overview](#architecture-overview)
3. [Calibration Process](#calibration-process)
4. [Voting Algorithm](#voting-algorithm)
5. [Perplexity and Evaluation](#perplexity-and-evaluation)
6. [Dual-Mask Approach](#dual-mask-approach)

---

## What is A_log and Why is A Diagonal?

### State Space Model Background

Mamba uses a **state space model (SSM)** with these equations:

```
x(t+1) = A·x(t) + B·u(t)    [State equation]
y(t) = C·x(t) + D·u(t)       [Output equation]
```

Where:
- `x(t)`: hidden state (size N=16)
- `u(t)`: input
- `y(t)`: output
- `A`: state transition matrix
- `B`, `C`, `D`: other parameters

### Why Diagonal A?

**Traditional SSMs:** A is a full N×N matrix (256 parameters per dimension)

**Mamba's innovation (Section 3.5.2):** Make A **diagonal** to:
- Reduce parameters: N instead of N²
- Speed up computation: element-wise ops instead of matrix multiply
- Independent evolution: each state dimension evolves separately

### What is A_log?

A must be **negative** for stability (decaying memory). We store `A_log = log(-A)` for numerical stability.

**Initialization** (mamba.py:307-308):
```python
A = repeat(torch.arange(1, 17), "n -> d n", d=2048)
# A = [[1, 2, 3, ..., 16],    # Each of 2048 rows
#      [1, 2, 3, ..., 16],
#      ...]
# Shape: (2048, 16)

self.A_log = nn.Parameter(torch.log(A))
# A_log = [[0.0, 0.693, 1.099, ..., 2.773],
#          [0.0, 0.693, 1.099, ..., 2.773],
#          ...]
```

**During forward pass** (mamba.py:370):
```python
A = -torch.exp(self.A_log.float())
# A = [[-1.0, -2.0, -3.0, ..., -16.0],
#      [-1.0, -2.0, -3.0, ..., -16.0],
#      ...]
```

**Meaning:** Each dimension gets a different decay rate:
- State dim 0: decay = -1 (slow decay, long memory)
- State dim 15: decay = -16 (fast decay, short memory)

**Structure:**
- A_log shape: **(D, N) = (2048, 16)**
- **D = 2048**: d_inner (expanded dimension after in_proj)
- **N = 16**: d_state (SSM state size)
- Each of 2048 channels has its own 16-dimensional state dynamics

---

## Architecture Overview

### Model Hierarchy

```
Mamba (full model)
  ├─ Embedding layer
  ├─ Layer 0: ResidualBlock
  │    ├─ RMSNorm
  │    └─ MambaBlock (stored in variable called "mixer")
  │         ├─ in_proj (Linear: d_model → 2*d_inner)
  │         ├─ conv1d (Causal convolution)
  │         ├─ x_proj (Linear: d_inner → dt_rank + 2*d_state)
  │         ├─ dt_proj (Linear: dt_rank → d_inner)
  │         ├─ A_log (Parameter: (d_inner, d_state))  ← WE PRUNE THIS
  │         ├─ D (Parameter: (d_inner,))
  │         └─ out_proj (Linear: d_inner → d_model)
  ├─ Layer 1: ResidualBlock
  │    └─ MambaBlock
  ...
  ├─ Layer 47: ResidualBlock
  │    └─ MambaBlock
  └─ LM Head
```

### Key Classes

**ResidualBlock** (mamba.py:243):
```python
class ResidualBlock(nn.Module):
    def __init__(self, args):
        self.mixer = MambaBlock(args)  # "mixer" = SSM block
        self.norm = RMSNorm(args.d_model)

    def forward(self, x):
        return self.mixer(self.norm(x)) + x  # Residual connection
```

**MambaBlock** (mamba.py:276):
- Contains A_log as a parameter
- Performs SSM computation (selective_scan)
- This is what we prune

---

## Calibration Process

### Why Calibration?

**Problem:** How do we know which A_log elements are important?

**Solution:** Observe how the model uses A_log on real data.

**Analogy:** Like watching a chef cook 64 meals to see which kitchen tools are actually used.

### Why 64 Samples?

**Balance:**
- Too few (4): Not representative
- Too many (1000): Diminishing returns, slow
- **64**: Empirically sufficient (from SparseGPT paper)

### Calibration Data Example

**Dataset: WikiText-2**
```python
sample_0 = "The Valkyrie Profile series has a long history..."
sample_1 = "In quantum mechanics, the Schrödinger equation..."
sample_2 = "The economy of Brazil is the largest..."
# ... 61 more samples

# Each tokenized to exactly 2048 tokens
tokens_0 = [464, 3797, 3042, 8557, 468, ..., 50256]  # len=2048
```

### Detailed Calibration Example

**Simplified setup for clarity:**
- A_log shape: (4, 2) instead of (2048, 16)
- Samples: 2 instead of 64
- Sequence length: 3 instead of 2048

```python
# Initial A_log
A_log = [[0.0, 0.693],    # channel 0
         [0.0, 0.693],    # channel 1
         [0.0, 0.693],    # channel 2
         [0.0, 0.693]]    # channel 3
```

**Sample 1: "The cat sat"**

Tokens: [464, 3797, 3042]

```python
# Forward through embeddings and projections
x = [[0.2, 0.5, -0.3, 0.1],   # "The" in 4 channels
     [0.4, -0.2, 0.6, 0.3],   # "cat"
     [-0.1, 0.7, 0.2, -0.4]]  # "sat"
# Shape: (1, 3, 4) - batch × seq_len × channels
```

**Tracking importance with scaler:**

```python
# After processing sample 1
self.scaler = [
    # Timestep 0 (processing "The")
    [[0.04, 0.25],   # channel 0: A_log[0,0] used 0.04, A_log[0,1] used 0.25
     [0.25, 0.04],   # channel 1
     [0.09, 0.01],   # channel 2
     [0.01, 0.16]],  # channel 3

    # Timestep 1 (processing "cat")
    [[0.16, 0.04],
     [0.04, 0.36],
     [0.36, 0.09],
     [0.09, 0.09]],

    # Timestep 2 (processing "sat")
    [[0.01, 0.49],
     [0.04, 0.04],
     [0.49, 0.04],
     [0.16, 0.16]]
]
# Shape: (L, D, N) = (3, 4, 2) - timesteps × channels × state_dims
```

**Interpretation:**
- `scaler[0][0][1] = 0.25`: A_log[0,1] heavily used at timestep 0
- `scaler[1][1][1] = 0.36`: A_log[1,1] heavily used at timestep 1
- `scaler[2][0][1] = 0.49`: A_log[0,1] heavily used at timestep 2

**Sample 2: "A dog runs"**

Accumulate to existing scaler:
```python
# After both samples
self.scaler = [
    [[0.08, 0.40],   # Was [0.04, 0.25], added [0.04, 0.15]
     [0.41, 0.10],
     [0.15, 0.05],
     [0.03, 0.28]],
    # ... timesteps 1 and 2
]
```

**After 64 real samples:** Robust importance estimates accumulated.

---

## Voting Algorithm

### Understanding `metric_t = (weight**2) * scaler[t]`

**Components:**
- `weight`: A_log values (what we're pruning)
- `weight**2`: Magnitude of each element
- `scaler[t]`: Importance at timestep t (from calibration)

**Why multiply?** An element is important if:
1. It has large magnitude (weight² large), AND
2. It's actively used (scaler[t] large)

### Concrete Voting Example

**At timestep 0:**

```python
# A_log (the weights)
weight = [[0.0, 0.693],
          [0.0, 0.693],
          [0.0, 0.693],
          [0.0, 0.693]]

# Weight magnitude
weight_squared = [[0.0, 0.48],
                  [0.0, 0.48],
                  [0.0, 0.48],
                  [0.0, 0.48]]

# Importance from calibration
scaler_0 = [[0.08, 0.40],
            [0.41, 0.10],
            [0.15, 0.05],
            [0.03, 0.28]]

# Combined metric (element-wise multiply)
metric_0 = [[0.0, 0.192],    # 0.48 * 0.40 = 0.192
            [0.0, 0.048],    # 0.48 * 0.10 = 0.048
            [0.0, 0.024],    # 0.48 * 0.05 = 0.024
            [0.0, 0.134]]    # 0.48 * 0.28 = 0.134
```

**Interpretation:**
- High metric → important → keep
- Low metric → unimportant → prune

### Complete Voting Process

**Goal:** Prune 50% (K=4 out of 8 elements)

```python
K = 4
counts = torch.zeros(8)  # Flat version

# Timestep 0: Vote to prune 4 smallest elements
metric_0_flat = [0.0, 0.192, 0.0, 0.048, 0.0, 0.024, 0.0, 0.134]
idx_t0 = [0, 2, 4, 5]  # Indices of 4 smallest
counts[idx_t0] += 1
# counts = [1, 0, 1, 0, 1, 1, 0, 0]

# Timestep 1: Vote
idx_t1 = [0, 2, 3, 4]
counts[idx_t1] += 1
# counts = [2, 0, 2, 1, 2, 1, 0, 0]

# Timestep 2: Vote
idx_t2 = [0, 2, 4, 5]
counts[idx_t2] += 1
# counts = [3, 0, 3, 1, 3, 2, 0, 0]
#           ↑     ↑     ↑  ↑  ← Top 4 vote-getters
```

**Final mask:** Prune K elements with most votes
```python
idx_final = [0, 2, 4, 5]  # Highest vote counts
mask_flat = [0, 1, 0, 1, 0, 0, 1, 1]  # 0=prune, 1=keep

mask_2d = [[0, 1],
           [0, 1],
           [0, 0],  # Row 2 completely pruned!
           [0, 1]]

A_log_pruned = A_log * mask_2d
             = [[0.0, 0.693],
                [0.0, 0.693],
                [0.0, 0.0],      # All zeros
                [0.0, 0.693]]
```

### Key Insight: Why Voting?

**Problem:** Different timesteps need different elements.

**Solution:** An element survives if it's important at **any** timestep, even if not all.

Example:
- Element X: critical at t=0, 1, 2 → gets 3 votes
- Element Y: critical at t=0 only → gets 1 vote
- Element Z: never critical → gets 0 votes

Even though Y is only used once, it gets a vote and might survive if overall importance is high.

---

## Perplexity and Evaluation

### What are Logits?

**Logits:** Raw output scores before softmax

```python
logits = model(input_ids)  # Shape: (batch, seq_len, vocab_size)

# Example: Next token after "The cat"
logits[0, 1, :] = [0.1, -0.5, 2.3, ..., 4.5]
#                  "a"  "the" "sat"    "down"
#                                        ↑ highest

# Convert to probabilities
probs = softmax(logits[0, 1, :])
# probs = [0.01, 0.005, 0.09, ..., 0.82]
#                                    ↑ P("down") = 82%
```

### Perplexity

**Perplexity** measures model surprise/confidence.

**Example:**
```
Input: "The cat sat on the"
Actual next: "mat"

Model predictions:
- P("down") = 0.82  ← Model strongly predicts this
- P("mat") = 0.02   ← Actual word unlikely!

Perplexity ∝ 1/P(actual) = 1/0.02 = 50  ← High = bad
```

**Lower perplexity = better model**

**After pruning:**
- Baseline: perplexity ≈ 10
- After 50% pruning: perplexity ≈ 12-15
- Goal: Minimize increase while maximizing sparsity

---

## Dual-Mask Approach

### Current Understanding

**Original idea (CORRECTED):**
- Generate separate mask for each timestep before stability
- Use mask from stable timestep for all remaining timesteps

**For layer 0 with t_stable=4:**
```
t=0: use mask_0 (from voting at t=0 only)
t=1: use mask_1 (from voting at t=1 only)
t=2: use mask_2 (from voting at t=2 only)
t=3: use mask_3 (from voting at t=3 only)
t=4 to 2047: use mask_4 (frozen for all remaining timesteps)
```

**This is dynamic → static pruning!**

### Implementation Approach: Option B

**Keep A_log unpruned, apply masks during forward pass**

**Why Option B?**
- Different timesteps need different elements
- Can't permanently zero A_log (would break early timesteps)
- Apply masks dynamically in selective_scan

**How it works:**

```python
# In MambaBlock:
self.masks = [mask_0, mask_1, ..., mask_t_stable]  # List of masks
self.t_stable = 4

# During forward pass (selective_scan):
A_base = -torch.exp(self.A_log)  # Full unpruned A

for i in range(sequence_length):
    if i < self.t_stable:
        A_masked = A_base * self.masks[i]  # Use timestep-specific mask
    else:
        A_masked = A_base * self.masks[self.t_stable]  # Use stable mask

    # Compute deltaA with masked A
    deltaA_i = torch.exp(delta[:, i:i+1] * A_masked)

    # State update
    x = deltaA_i * x + deltaB_u[:, i]
```

### Trade-offs

**Advantages:**
- True dynamic pruning
- Each timestep optimized independently
- No permanent damage to A_log

**Challenges:**
- More memory (store t_stable masks)
- More compute (mask application per timestep)
- More complex implementation

---

## Implementation Files

### Files to Create

1. **prune/sparsessm_dual_mask.py**
   - `SparseSSMDualMask` class
   - `prune_per_timestep()` method

2. **prune/dual_mask_method.py**
   - `dual_mask_sequential()` entry point
   - Loads stability data
   - Applies dual masks

3. **model/mamba.py** (modify)
   - Add `masks` and `t_stable` to `MambaBlock`
   - Add `set_dual_masks()` method
   - Modify `selective_scan()` to use timestep-dependent masks

4. **main.py** (modify)
   - Register `dual_mask` method

### Next Steps

1. Implement `SparseSSMDualMask.prune_per_timestep()`
2. Modify `MambaBlock.selective_scan()` for dynamic masking
3. Create `dual_mask_sequential()` entry point
4. Run experiment and compare perplexity vs baseline

---

## References

- **Mamba Paper:** Section 3.5.2 (diagonal A structure)
- **SparseGPT Paper:** Calibration methodology (64 samples)
- **SparseSSM Paper:** Timestep-aware voting algorithm
- **Stability Analysis:** experiments/first_stable_085/

---

**Last Updated:** 2025-11-04
**Author:** Technical documentation for dual-mask dynamic pruning research

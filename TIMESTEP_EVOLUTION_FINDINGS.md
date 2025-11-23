# Timestep Evolution Analysis - Key Findings

**Date:** November 1, 2025
**Analysis:** Per-Timestep Mask Evolution in SparseSSM Pruning
**Layers Analyzed:** 0 (early), 15 (middle), 31 (late)

---

## Executive Summary

We discovered a **remarkably consistent structural pattern** in how pruning masks evolve across timesteps during SparseSSM's voting algorithm:

1. **Row-wise structure stabilizes extremely early** (t=10, ~0.5% of sequence)
2. **Column-wise structure never stabilizes** (continues evolving through t=2047, 100%)
3. **This pattern is identical across all network depths** (early, middle, late layers)

---

## Methodology

### Setup
- **Model:** Mamba-370M
- **Dataset:** WikiText-2 (64 calibration samples)
- **Sparsity:** 50%
- **Recording:** Saved masks every 10 timesteps (t=0, 10, 20, ..., 2047)
- **Matrix Shape:** A_log is (D=2048, N=16) per layer

### Implementation
Created `sparsessm_timestep_analysis.py` - a variant of SparseSSM that records the pruning mask at each timestep during the voting algorithm. This allows us to see how the mask evolves as votes accumulate.

---

## Key Findings

### Finding 1: Universal Early Row Stabilization

**All three layers show identical behavior:**

| Layer | Row Stable At | % of Sequence |
|-------|---------------|---------------|
| 0     | t=10          | 0.5%          |
| 15    | t=10          | 0.5%          |
| 31    | t=10          | 0.5%          |

**Interpretation:**
- Which rows to prune is decided based on the **first 10 timesteps** of hidden state evolution
- This decision is made with <1% of sequence information
- The pattern is consistent regardless of layer depth

### Finding 2: Column Structure Never Stabilizes

**All three layers:**

| Layer | Column Stable At | % of Sequence |
|-------|------------------|---------------|
| 0     | t=2047           | 100%          |
| 15    | t=2047           | 100%          |
| 31    | t=2047           | 100%          |

**Interpretation:**
- Column-wise pruning patterns (which state dimensions to prune) continue changing throughout the **entire sequence**
- Requires full context (all 2048 timesteps) to stabilize
- SSM state dimension importance is context-dependent across the full sequence

### Finding 3: Layer-Specific Row Pruning Intensity

While the **timing** is identical, the **amount** of row-level pruning varies dramatically:

| Layer | Fully Pruned Rows | % of D=2048 |
|-------|-------------------|-------------|
| 0     | 64                | 3.1%        |
| 15    | 17                | 0.8%        |
| 31    | 467               | 22.8%       |

**Interpretation:**
- **Late layers** (31) exhibit much stronger row-level structure
- **Early/middle layers** have more distributed pruning
- This aligns with your previous finding that late layers (24-47) show more structured patterns

### Finding 4: No Columns Are Fully Pruned

**All three layers:**
- `final_col_fully_pruned = 0`

**Interpretation:**
- No SSM state dimension (column) is completely eliminated at 50% sparsity
- All 16 state dimensions remain partially active
- Supports your earlier column analysis showing all dimensions are utilized

---

## Connection to Previous Research

### 1. Your Summation Method Success
Your summation variant (`sparsessm_summation.py`) directly sums importance across timesteps:
```python
scaler_sum = self.scaler.float().sum(dim=0)  # (D, N)
```

**Why it works better:**
- Our analysis shows column patterns need **all** timesteps to stabilize
- Direct summation captures the full temporal context
- Original voting may undersample early stabilized rows vs late-evolving columns

### 2. Your Column Analysis
Your `column_analysis.py` found that certain columns are consistently heavily pruned across layers.

**New insight:**
- Column importance is computed using the **full sequence** (not just early timesteps)
- This explains why column patterns are consistent across layers - they all use the same full-context information

### 3. Your Stability Analysis
Your `sparsessm_first_stable.py` tracks when masks stabilize using Jaccard similarity.

**Validation:**
- Our findings confirm that stabilization depends on **which structure** you track
- Row-wise: Stabilizes early (~t=10)
- Element-wise: May vary (your earlier findings)
- Column-wise: Never stabilizes (needs full sequence)

---

## Implications for Future Work

### 1. Early-Exit Row Pruning
**Opportunity:** Since rows stabilize at t=10, we could:
- Run 10 timesteps → Determine row mask
- Apply row mask for remaining timesteps
- Save computation on rows known to be pruned

### 2. Two-Phase Pruning
**Proposal:**
```python
# Phase 1: Early row selection (t=0 to t=10)
row_importance = compute_importance(timesteps=10)
row_mask = prune_rows(row_importance)

# Phase 2: Full column selection (t=0 to t=2047)
col_importance = compute_importance(timesteps=2048)
col_mask = prune_cols(col_importance)

# Combine
final_mask = row_mask & col_mask
```

### 3. Sequence Length Sensitivity
**Question for investigation:**
- What happens with shorter sequences (e.g., 512 tokens)?
- Does row stabilization still occur at t=10?
- Do column patterns need the full shorter sequence?

### 4. Connection to SSM Theory
**Hypothesis:**
- Rows ~ "forgetting factors" (exponential decay, decided early)
- Columns ~ "state dimensions" (context-dependent, need full sequence)
- This aligns with the SSM recurrence: `h_t = ΔA_t ⊙ h_{t-1} + ΔB_t ⊙ x_t`

---

## Visualizations

### Layer 0 (Early)
```
experiments/timestep_evolution_layer0/2025-11-01_16-01-38/timestep_visualizations/
├── layer00_mask_evolution.png          # 12 snapshots from t=0 to t=2047
├── layer00_structural_evolution.png    # Metrics over time
├── layer00_column_evolution.png        # Column-wise heatmap
└── layer00_pattern_emergence.json      # Stabilization timesteps
```

### Layer 15 (Middle)
```
experiments/timestep_evolution_layer15/2025-11-01_16-13-38/timestep_visualizations/
├── layer15_mask_evolution.png
├── layer15_structural_evolution.png
├── layer15_column_evolution.png
└── layer15_pattern_emergence.json
```

### Layer 31 (Late)
```
experiments/timestep_evolution_layer31/2025-11-01_16-14-38/timestep_visualizations/
├── layer31_mask_evolution.png
├── layer31_structural_evolution.png
├── layer31_column_evolution.png
└── layer31_pattern_emergence.json
```

---

## Technical Details

### Per-Timestep Voting Algorithm

At each timestep t:
1. Compute importance: `metric_t = (A_log²) × h_{t-1}²`
2. Select K least important elements → "vote to prune these"
3. Accumulate votes: `counts[idx_t] += 1`
4. Save mask at intervals (every 10 timesteps)

Final mask after all timesteps:
- Prune the K elements with **most votes** across all timesteps

### Stabilization Detection

We detect when a structure stabilizes by tracking changes over time:
- Compute per-row/column pruning rates at each saved timestep
- Measure change from previous timestep
- Structure "stabilizes" when change drops below 10% of maximum change

---

## Recommended Next Steps

1. **Validate with different sparsity levels**
   - Test 30%, 70% sparsity
   - Does row stabilization timing change?

2. **Test on different models**
   - Mamba-130M, Mamba-790M, Mamba-1.4B
   - Is t=10 universal or model-size dependent?

3. **Implement two-phase pruning**
   - Measure speedup from early row pruning
   - Compare accuracy vs original method

4. **Analyze relationship with perplexity**
   - Your summation method gave better perplexity
   - Does it correlate with column pattern preservation?

5. **Extend to other SSM architectures**
   - Test on S4, S5 models
   - Is this Mamba-specific or general to SSMs?

---

## Files Created

```
SparseSSM/
├── prune/
│   └── sparsessm_timestep_analysis.py     # New pruning variant with recording
├── analyze_timestep_evolution.py           # Visualization script
├── TIMESTEP_ANALYSIS_GUIDE.md             # Usage guide
└── TIMESTEP_EVOLUTION_FINDINGS.md         # This report
```

---

## Conclusion

This analysis reveals a fundamental asymmetry in how SparseSSM pruning decisions are made:

- **Row structure** (which sequences to attend to): Decided in first 0.5% of sequence
- **Column structure** (which state dimensions to use): Requires full 100% context

This has significant implications for:
1. Computational efficiency (early-exit row pruning)
2. Understanding SSM dynamics (forgetting vs memory)
3. Improving pruning algorithms (two-phase approach)
4. Explaining why your summation method works better

The consistency across layers (0, 15, 31) suggests this is a **fundamental property** of how SSMs process sequences, not a layer-specific artifact.

---

**Generated:** November 1, 2025
**Contact:** Research team working on SparseSSM extensions

# Cascaded Dual-Mask Experiment - Preliminary Findings

## Experiment Running
- **Start time**: 2025-11-07 19:27
- **Current status**: Layer 18/48 (37.5% complete)
- **ETA**: ~20:16

## Key Hypothesis
Does applying mask_0 (from t=0) before generating mask_final (from t=1-2047) lead to different pruning decisions?

## Method Comparison

### Independent True Dual-Mask (Completed - PPL=33.26)
1. Calibrate all timesteps 0-2047 on unpruned model
2. Generate mask_0 from h[0]
3. Generate mask_final from voting on h[1:2047]
4. Apply both masks during inference
5. **Result**: Masks are IDENTICAL (100% Jaccard overlap)

### Cascaded True Dual-Mask (Running)
1. Calibrate timestep 0 on unpruned model → generate mask_0
2. **Apply mask_0 to the layer**
3. Calibrate timesteps 1-2047 on PRUNED model (with mask_0) → generate mask_final
4. Apply both masks during inference
5. **Result**: Masks are VERY DIFFERENT (~15% Jaccard overlap)

## Jaccard Overlap Analysis (Cascaded)

| Layer | Overlap | Layer | Overlap |
|-------|---------|-------|---------|
| 00    | 0.177   | 09    | 0.146   |
| 01    | 0.124   | 10    | 0.160   |
| 02    | 0.158   | 11    | 0.149   |
| 03    | 0.142   | 12    | 0.171   |
| 04    | 0.116   | 13    | 0.190   |
| 05    | 0.112   | 14    | 0.179   |
| 06    | 0.097   | 15    | 0.192   |
| 07    | 0.112   | 16    | 0.178   |
| 08    | 0.160   | 17    | 0.182   |

**Average overlap**: ~15%  
**Interpretation**: 85% of pruned parameters are DIFFERENT between mask_0 and mask_final

## Implications

1. **Independent approach fails**: When both masks come from unpruned calibration, they converge to the same solution (no benefit from dual-mask)

2. **Cascaded approach succeeds in differentiation**: Applying mask_0 changes the hidden state dynamics enough that mask_final selects different parameters

3. **Theoretical validation**: This confirms that the pruned model's behavior at t=0 influences what should be pruned at t≥1

## Pending
- [ ] Wait for experiment completion (~30 min)
- [ ] Check final perplexity
- [ ] Compare against baselines:
  - Baseline (unpruned): PPL = 19.27
  - Independent dual-mask: PPL = 33.26
  - Multi-mask (broken): PPL = 276.85

## Questions for Analysis
1. Will cascaded approach outperform independent? (PPL < 33.26?)
2. Will it approach baseline performance? (PPL ≈ 19.27?)
3. Does mask differentiation correlate with performance?

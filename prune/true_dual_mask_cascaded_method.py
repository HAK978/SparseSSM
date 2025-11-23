"""
True Dual-Mask Pruning with CASCADED calibration

Key difference:
1. Calibrate t=0 on unpruned model → generate mask_0
2. Apply mask_0 to the layer
3. Calibrate t=1-2047 on model WITH mask_0 applied → generate mask_final
"""

import torch
import os
import json
from time import perf_counter
from prune.sparsessm_true_dual_cascaded import SparseSSMTrueDualCascaded


def true_dual_mask_cascaded_sequential(model, args, dev, logger, inps):
    """
    Apply cascaded true dual-mask pruning.

    Args:
        model: Mamba model to prune
        args: Arguments from command line
        dev: Device (cuda/cpu)
        logger: Logger instance
        inps: Calibration data inputs
    """
    # Create output directory
    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "true_dual_cascaded")
    os.makedirs(out_dir, exist_ok=True)

    timings = {
        "L": int(model.seqlen),
        "nsamples": int(args.nsamples),
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }

    logger.info(f"=== True Dual-Mask CASCADED Pruning ===")
    logger.info(f"Sparsity: {args.sparsity}")
    logger.info(f"Calibration samples: {args.nsamples}")
    logger.info(f"Sequence length: {model.seqlen}")
    logger.info(f"Strategy: mask_0 (t=0 unpruned) → APPLY → mask_final (t=1-2047 with mask_0)")

    for i, layer in enumerate(model.layers):
        if not (args.minlayer <= i < args.maxlayer):
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Layer {i} - True Dual-Mask CASCADED Pruning")
        logger.info(f"{'='*60}")

        # Move layer to device
        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)

        # Create pruner
        ssm_cascaded = SparseSSMTrueDualCascaded(
            A_log,
            model.seqlen,
            layer_idx=i,
            save_dir=out_dir
        )

        t0_calib = perf_counter()

        # ===== PHASE 1: Calibrate timestep 0 (UNPRUNED) =====
        logger.info(f"  Phase 1: Calibrating timestep 0 (unpruned)...")

        with torch.no_grad():
            for batch_idx in range(args.nsamples):
                # Forward pass to collect h[0]
                _ = layer(inps[batch_idx].unsqueeze(0))

                # Collect ONLY h[0] (initial state is at index 0)
                h_0 = layer.mixer.h[0]  # Shape: (B, D, N) where B=1
                ssm_cascaded.add_batch_timestep_0(h_0[0])  # Remove batch dim

                # Clear buffer
                layer.mixer.h = []

        # ===== Generate mask_0 =====
        logger.info(f"  Generating mask_0 from timestep 0...")

        # Temporarily generate mask_0 (we'll regenerate both later, but need mask_0 now)
        num_elements = A_log.shape[0] * A_log.shape[1]
        K = int(round(args.sparsity * num_elements))

        scaler_0 = ssm_cascaded.h_0_sum / ssm_cascaded.nsamples
        metric_0 = (A_log ** 2) * scaler_0
        flat_0 = metric_0.view(-1)
        _, idx_0 = flat_0.topk(K, largest=False)

        mask_flat_0 = torch.ones(num_elements, device=dev)
        mask_flat_0[idx_0] = 0.0
        mask_0_temp = (mask_flat_0.view(A_log.shape[0], A_log.shape[1]) > 0)

        # ===== PHASE 2: Apply mask_0 and calibrate t=1-2047 =====
        logger.info(f"  Phase 2: Applying mask_0 and calibrating t=1-2047...")

        # Apply mask_0 to the layer
        layer.mixer.set_true_dual_masks([mask_0_temp, mask_0_temp])  # Use mask_0 for all timesteps temporarily

        with torch.no_grad():
            for batch_idx in range(args.nsamples):
                # Forward pass with mask_0 applied
                _ = layer(inps[batch_idx].unsqueeze(0))

                # Collect h[1] to h[2047] (skip h[0] which is index 0)
                h_rest = torch.stack(layer.mixer.h[1:model.seqlen], dim=0)  # (L-1, D, N)
                ssm_cascaded.add_batch_timesteps_rest(h_rest)

                # Clear buffer
                layer.mixer.h = []

        t1_calib = perf_counter()
        calib_time = t1_calib - t0_calib
        logger.info(f"  Total calibration time: {calib_time:.2f}s")

        # ===== Generate both masks =====
        logger.info(f"  Generating final masks (mask_0 and mask_final)...")
        t0_prune = perf_counter()

        masks, weight_unpruned = ssm_cascaded.prune_cascaded(args.sparsity)

        t1_prune = perf_counter()
        prune_time = t1_prune - t0_calib
        logger.info(f"  Pruning time: {prune_time:.2f}s")

        # ===== Set final masks in layer =====
        layer.mixer.set_true_dual_masks(masks)
        logger.info(f"  ✓ Cascaded dual masks set (mask_0 from unpruned, mask_final from pruned)")

        # Keep A_log unpruned
        layer.mixer.A_log = torch.nn.Parameter(weight_unpruned.cpu())

        # Free memory
        ssm_cascaded.free()
        del ssm_cascaded

        # ===== Update inputs for next layer =====
        logger.info(f"  Updating inputs for next layer...")
        t0_update = perf_counter()

        layer = layer.to(dev)
        inps = inps.to(dev)
        outs = torch.zeros_like(inps).to(dev)

        with torch.no_grad():
            for batch_idx in range(args.nsamples):
                outs[batch_idx] = layer(inps[batch_idx].unsqueeze(0)).squeeze(0)
                layer.mixer.h = []

        t1_update = perf_counter()
        update_time = t1_update - t0_update
        logger.info(f"  Input update time: {update_time:.2f}s")

        # Move layer back to CPU
        layer = layer.cpu()
        torch.cuda.empty_cache()

        # Swap inputs for next layer
        inps, outs = outs, inps

        # Record timings
        timings["layers"].append({
            "layer": i,
            "calibration_time_s": calib_time,
            "prune_time_s": prune_time,
            "update_time_s": update_time,
        })
        timings["total_calib_s"] += calib_time
        timings["total_prune_s"] += prune_time

        logger.info(f"  Layer {i} complete!")

    # Save timings
    times_path = os.path.join(args.base_dir, args.experiment_name, args.run_time, "timings.json")
    with open(times_path, "w") as f:
        json.dump(timings, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"True Dual-Mask CASCADED Pruning Complete!")
    logger.info(f"Total calibration time: {timings['total_calib_s']:.2f}s")
    logger.info(f"Total pruning time: {timings['total_prune_s']:.2f}s")
    logger.info(f"{'='*60}")

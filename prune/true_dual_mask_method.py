"""
True Dual-Mask Pruning Orchestration

Applies 2-mask strategy:
- Mask 0 at timestep 0
- Mask final at timesteps 1-2047
"""

import torch
import os
import json
from time import perf_counter
from prune.sparsessm_true_dual_mask import SparseSSMTrueDualMask


def true_dual_mask_sequential(model, args, dev, logger, inps):
    """
    Apply true dual-mask pruning (exactly 2 masks per layer).

    Args:
        model: Mamba model to prune
        args: Arguments from command line
        dev: Device (cuda/cpu)
        logger: Logger instance
        inps: Calibration data inputs
    """
    # Create output directory
    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "true_dual_masks")
    os.makedirs(out_dir, exist_ok=True)

    timings = {
        "L": int(model.seqlen),
        "nsamples": int(args.nsamples),
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }

    logger.info(f"=== True Dual-Mask Pruning (2 masks only) ===")
    logger.info(f"Sparsity: {args.sparsity}")
    logger.info(f"Calibration samples: {args.nsamples}")
    logger.info(f"Sequence length: {model.seqlen}")
    logger.info(f"Strategy: mask_0 (t=0) + mask_final (t=1-2047 voting)")

    for i, layer in enumerate(model.layers):
        if not (args.minlayer <= i < args.maxlayer):
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Layer {i} - True Dual-Mask Pruning")
        logger.info(f"{'='*60}")

        # Move layer to device
        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)

        # Create pruner
        ssm_dual = SparseSSMTrueDualMask(
            A_log,
            model.seqlen,
            layer_idx=i,
            save_dir=out_dir
        )

        # === Calibration phase ===
        logger.info(f"  Calibrating on {args.nsamples} samples...")
        t0_calib = perf_counter()

        outs = torch.zeros_like(inps)

        with torch.no_grad():
            for batch_idx in range(args.nsamples):
                # Forward pass to collect hidden states
                outs[batch_idx] = layer(inps[batch_idx].unsqueeze(0))

                # Collect hidden states h[0], h[1], ..., h[L-1]
                act = torch.stack(layer.mixer.h[0:model.seqlen], dim=0)  # (L, D, N)
                ssm_dual.add_batch(act)

                # Clear hidden state buffer
                layer.mixer.h = []

        t1_calib = perf_counter()
        calib_time = t1_calib - t0_calib
        logger.info(f"  Calibration time: {calib_time:.2f}s")

        # === Pruning phase ===
        logger.info(f"  Generating 2 masks (mask_0 and mask_final)...")
        t0_prune = perf_counter()

        masks, weight_unpruned = ssm_dual.prune_true_dual(args.sparsity)

        t1_prune = perf_counter()
        prune_time = t1_prune - t0_prune
        logger.info(f"  Pruning time: {prune_time:.2f}s")

        # === Set masks in layer ===
        # Store both masks in the layer
        layer.mixer.set_true_dual_masks(masks)
        logger.info(f"  ✓ True dual masks set (2 masks)")

        # Keep A_log unpruned (masks applied during forward pass)
        layer.mixer.A_log = torch.nn.Parameter(weight_unpruned.cpu())

        # Free memory
        ssm_dual.free()
        del ssm_dual

        # === Update inputs for next layer ===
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
    logger.info(f"True Dual-Mask Pruning Complete!")
    logger.info(f"Total calibration time: {timings['total_calib_s']:.2f}s")
    logger.info(f"Total pruning time: {timings['total_prune_s']:.2f}s")
    logger.info(f"{'='*60}")

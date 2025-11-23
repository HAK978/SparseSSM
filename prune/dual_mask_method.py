"""
Dual-Mask Dynamic Pruning Entry Point

Loads stability timesteps from first_stable_085 experiment and
applies per-timestep masks before stability, stable mask after.
"""

import torch
import os
import json
from time import perf_counter
from prune.sparsessm_dual_mask import SparseSSMDualMask


def dual_mask_sequential(model, args, dev, logger, inps):
    """
    Apply dual-mask dynamic pruning to all layers.

    Args:
        model: Mamba model to prune
        args: Arguments from command line
        dev: Device (cuda/cpu)
        logger: Logger instance
        inps: Calibration data inputs
    """
    # Path to stability data
    stability_dir = os.path.join(
        args.base_dir,
        "first_stable_085",
        "2025-10-15_01-54-13",
        "stability"
    )

    if not os.path.exists(stability_dir):
        raise FileNotFoundError(
            f"Stability data not found at {stability_dir}. "
            f"Please run first_stable experiment first."
        )

    logger.info(f"Loading stability data from: {stability_dir}")

    # Create output directory
    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "dual_masks")
    os.makedirs(out_dir, exist_ok=True)

    timings = {
        "L": int(model.seqlen),
        "nsamples": int(args.nsamples),
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }

    logger.info(f"=== Dual-Mask Dynamic Pruning ===")
    logger.info(f"Sparsity: {args.sparsity}")
    logger.info(f"Calibration samples: {args.nsamples}")
    logger.info(f"Sequence length: {model.seqlen}")

    for i, layer in enumerate(model.layers):
        if not (args.minlayer <= i < args.maxlayer):
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Layer {i} - Dual-Mask Pruning")
        logger.info(f"{'='*60}")

        # Load stability data for this layer
        stability_file = os.path.join(stability_dir, f"stability_layer_{i}.json")

        if not os.path.exists(stability_file):
            logger.warning(f"Stability file not found: {stability_file}. Skipping layer {i}.")
            continue

        with open(stability_file, 'r') as f:
            stability_data = json.load(f)

        t_stable = stability_data['stable_timestep']
        logger.info(f"  Stability timestep: {t_stable} ({t_stable/model.seqlen*100:.2f}% of sequence)")

        # Move layer to device
        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)

        # Create dual-mask pruner
        ssm_dual = SparseSSMDualMask(
            A_log,
            model.seqlen,
            layer_idx=i,
            save_dir=out_dir
        )

        # Calibration phase
        logger.info(f"  Calibrating on {args.nsamples} samples...")
        t0_calib = perf_counter()

        for batch_idx in range(args.nsamples):
            ssm_dual.add_batch(inps[batch_idx])

        t1_calib = perf_counter()
        calib_time = t1_calib - t0_calib
        timings["total_calib_s"] += calib_time
        logger.info(f"  Calibration time: {calib_time:.2f}s")

        # Pruning phase: generate per-timestep masks
        logger.info(f"  Generating {t_stable + 1} masks...")
        t0_prune = perf_counter()

        masks, weight_unpruned = ssm_dual.prune_per_timestep(args.sparsity, t_stable)

        t1_prune = perf_counter()
        prune_time = t1_prune - t0_prune
        timings["total_prune_s"] += prune_time
        logger.info(f"  Pruning time: {prune_time:.2f}s")
        logger.info(f"  Generated {len(masks)} masks")

        # IMPORTANT: Keep A_log unpruned (Option B)
        # layer.mixer.A_log.data remains unchanged

        # Apply dual masks to the layer
        layer.mixer.set_dual_masks(masks, t_stable)

        # Free memory
        ssm_dual.free()

        # Record timings
        layer_timing = {
            "layer": i,
            "t_stable": int(t_stable),
            "num_masks": len(masks),
            "calib_s": float(calib_time),
            "prune_s": float(prune_time),
        }
        timings["layers"].append(layer_timing)

        # Update inputs for next layer (pass through pruned layer)
        logger.info(f"  Updating inputs for next layer...")
        t0_update = perf_counter()

        for batch_idx in range(args.nsamples):
            # Add batch dimension (shape: L,D -> 1,L,D), pass through layer, remove batch dim
            inps[batch_idx] = layer(inps[batch_idx].unsqueeze(0)).squeeze(0)
            # Clear hidden states
            layer.mixer.h = []

        t1_update = perf_counter()
        logger.info(f"  Input update time: {t1_update - t0_update:.2f}s")

        # Move layer back to CPU to save GPU memory
        layer.cpu()
        torch.cuda.empty_cache()

        logger.info(f"  Layer {i} complete!")

    # Save timing information
    timing_file = os.path.join(out_dir, "timings.json")
    with open(timing_file, "w") as f:
        json.dump(timings, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Dual-Mask Pruning Complete")
    logger.info(f"{'='*60}")
    logger.info(f"Total calibration time: {timings['total_calib_s']:.2f}s")
    logger.info(f"Total pruning time: {timings['total_prune_s']:.2f}s")
    logger.info(f"Results saved to: {out_dir}")

    return model

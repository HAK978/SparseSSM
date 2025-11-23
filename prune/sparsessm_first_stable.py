"""
SparseSSM First Stable Timestep Pruning
Uses the first timestep where Jaccard similarity exceeds a threshold
"""

import math
import time
import torch
import torch.nn as nn
import json
import os 
from time import perf_counter
from utils.model_utils import setup_logger


class SparseSSM_FirstStable:
    """
    Finds the first timestep where pruning decisions stabilize,
    then uses that timestep for the final pruning decision.
    
    This tests the hypothesis that we don't need all L timesteps,
    just enough to reach stability.
    """
    def __init__(self, weight, L, stability_threshold=0.85):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.stability_threshold = stability_threshold
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)
        
        # Track per-timestep decisions for stability analysis
        self.idx_per_t = []
        self.stable_timestep = None
        self.stability_jaccards = []

    def add_batch(self, inp):
        """Accumulate squared activations (same as original)"""
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def find_first_stable_timestep(self, K):
        """
        Find the first timestep where Jaccard similarity exceeds threshold.
        
        Returns:
            stable_t: First timestep index where stability is reached
            jaccards: List of Jaccard values across timesteps
        """
        if len(self.idx_per_t) < 2:
            return 0, []  # Not enough data
        
        jaccards = []
        for t in range(len(self.idx_per_t) - 1):
            set_t = self.idx_per_t[t]
            set_t_plus_1 = self.idx_per_t[t + 1]
            
            intersection = len(set_t.intersection(set_t_plus_1))
            union = len(set_t.union(set_t_plus_1))
            jaccard = intersection / union if union > 0 else 0.0
            jaccards.append(jaccard)
            
            # Check if we've reached stability
            if jaccard >= self.stability_threshold:
                return t, jaccards
        
        # If never stable, use last timestep
        return len(self.idx_per_t) - 1, jaccards

    def prune(self, sparsity):
        """
        Prune using first-stable-timestep strategy:
        1. Compute importance at each timestep
        2. Find candidate pruning sets per timestep
        3. Find first timestep where decisions stabilize
        4. Use THAT timestep for final decision
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            return self.weight
        if K >= num_elements:
            return torch.zeros_like(self.weight)

        # Phase 1: Collect per-timestep pruning candidates
        self.idx_per_t.clear()
        for t in range(self.L):
            metric_t = (self.weight**2) * self.scaler[t]
            flat = metric_t.view(-1)
            _, idx_t = flat.topk(K, largest=False)
            self.idx_per_t.append(set(idx_t.detach().cpu().tolist()))

        # Phase 2: Find first stable timestep
        stable_t, jaccards = self.find_first_stable_timestep(K)
        self.stable_timestep = stable_t
        self.stability_jaccards = jaccards
        
        # Phase 3: Use the stable timestep for final decision
        metric_stable = (self.weight**2) * self.scaler[stable_t]
        flat = metric_stable.view(-1)
        _, idx_final = flat.topk(K, largest=False)
        
        mask = torch.ones(num_elements, device=self.dev, dtype=self.weight.dtype)
        mask[idx_final] = 0.0
        
        return (self.weight * mask.view(self.rows, self.columns)).to(self.weight.dtype)

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential_first_stable(model, args, dev, logger, inps):
    """
    Sequential pruning using first-stable-timestep strategy.
    
    Key difference from original:
    - Still processes all timesteps (needed for accurate stability detection)
    - But uses only the FIRST STABLE timestep for pruning decision
    - Saves detailed stability analysis per layer
    """
    stability_threshold = getattr(args, 'stability_threshold', 0.85)
    
    logger.info(f"=== First Stable Timestep Pruning ===")
    logger.info(f"Stability threshold: {stability_threshold}")
    
    timings = {
        "L": int(model.seqlen),
        "nsamples": int(args.nsamples),
        "stability_threshold": stability_threshold,
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }
    
    # Create output directory for stability analysis
    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "stability")
    os.makedirs(out_dir, exist_ok=True)

    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning with first-stable-timestep...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)
        ssm = SparseSSM_FirstStable(A_log, model.seqlen, stability_threshold=stability_threshold)
        outs = torch.zeros_like(inps)

        # Calibration phase (still need all timesteps to find stability point)
        t0 = perf_counter()
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
                ssm.add_batch(act.unsqueeze(0))
                layer.mixer.h = []
        calib_s = perf_counter() - t0

        # Pruning phase (uses first stable timestep)
        t1 = perf_counter()
        A_log = ssm.prune(args.sparsity)
        prune_s = perf_counter() - t1

        layer.mixer.A_log = torch.nn.Parameter(A_log.cpu())
        
        # Log stability info
        stable_t = ssm.stable_timestep
        jaccards = ssm.stability_jaccards
        if jaccards:
            avg_jaccard = sum(jaccards[:stable_t+1]) / (stable_t + 1) if stable_t > 0 else jaccards[0]
            logger.info(f"  Layer {i}: Stable at t={stable_t} ({stable_t/model.seqlen*100:.1f}% through), "
                       f"Jaccard={jaccards[stable_t]:.4f}, Avg={avg_jaccard:.4f}")
        
        # Save detailed stability analysis
        stability_data = {
            "layer": i,
            "stable_timestep": int(stable_t),
            "stable_timestep_pct": float(stable_t / model.seqlen * 100),
            "stability_threshold": stability_threshold,
            "jaccards": [float(j) for j in jaccards] if len(jaccards) < 100 else jaccards[:100],
            "num_timesteps_checked": len(jaccards),
            "final_jaccard": float(jaccards[stable_t]) if stable_t < len(jaccards) else None,
        }
        
        with open(os.path.join(out_dir, f"stability_layer_{i}.json"), "w") as f:
            json.dump(stability_data, f, indent=2)
        
        ssm.free()

        # Re-run forward pass with pruned weights
        layer = layer.to(dev)
        inps = inps.to(dev)
        outs = torch.zeros_like(inps).to(dev)
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                layer.mixer.h = []

        layer = layer.cpu()
        del layer
        del ssm
        inps, outs = outs, inps

        timings["layers"].append({
            "layer": i, 
            "calibration_time_s": calib_s, 
            "prune_time_s": prune_s,
            "stable_timestep": stable_t,
            "stable_timestep_pct": stable_t / model.seqlen * 100,
        })
        timings["total_calib_s"] += calib_s
        timings["total_prune_s"] += prune_s

    # Save timings with stability info
    times_path = os.path.join(args.base_dir, args.experiment_name, args.run_time, "timings.json")
    os.makedirs(os.path.dirname(times_path), exist_ok=True)
    with open(times_path, "w") as f:
        json.dump(timings, f, indent=2)
    
    logger.info(f"Total calibration time: {timings['total_calib_s']:.2f}s")
    logger.info(f"Total pruning time: {timings['total_prune_s']:.2f}s")
    logger.info(f"Saved stability analysis to {out_dir}")
    logger.info(f"Saved timings to {times_path}")
def ts_sequential(model, args, dev, logger, inps):
    """Use first stable timestep mask for pruning."""
    return ts_sequential_first_stable(model, args, dev, logger, inps)
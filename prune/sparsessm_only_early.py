import math
import time
import torch
import torch.nn as nn
import json
import os 

from time import perf_counter
from utils.model_utils import setup_logger


class SparseSSM:
    def __init__(self, weight, L, stability_threshold=0.85, min_stable_steps=3):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)
        
        # Stability tracking
        self.stability_threshold = stability_threshold
        self.min_stable_steps = min_stable_steps
        self.stable_timestep = None
        self.jaccard_history = []

    def add_batch(self, inp):
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def prune(self, sparsity, layer_idx=None):
        """INVERSE: Only prune BEFORE stability, stop after reaching stable state."""
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            return self.weight
        if K >= num_elements:
            return torch.zeros_like(self.weight)

        counts = torch.zeros(num_elements, device=self.dev)
        idx_per_t = []

        for t in range(self.L):
            metric_t = (self.weight**2) * self.scaler[t]
            flat = metric_t.view(-1)
            _, idx_t = flat.topk(K, largest=False)
            
            idx_per_t.append(set(idx_t.detach().cpu().tolist()))
            
            # Calculate Jaccard with previous timestep
            if t > 0:
                prev_set = idx_per_t[t-1]
                curr_set = idx_per_t[t]
                inter = len(prev_set.intersection(curr_set))
                union = len(prev_set.union(curr_set))
                jacc = inter / union if union > 0 else 0.0
                self.jaccard_history.append(jacc)
                
                # Check if we've reached stability
                if (self.stable_timestep is None and 
                    len(self.jaccard_history) >= self.min_stable_steps):
                    recent = self.jaccard_history[-self.min_stable_steps:]
                    if all(j >= self.stability_threshold for j in recent):
                        self.stable_timestep = t
                        print(f"    Layer {layer_idx}: Reached stability at t={t}, STOPPING early pruning")
                        break  # STOP processing further timesteps
            
            # INVERSE: Only count votes BEFORE stability
            if self.stable_timestep is None:
                counts[idx_t] += 1

        # Info logging
        if self.stable_timestep is None:
            print(f"    Layer {layer_idx}: Never reached stability, used all timesteps")
        else:
            print(f"    Layer {layer_idx}: Stopped at t={self.stable_timestep}, used {self.stable_timestep} early timesteps")

        # Final mask from voting
        total_votes = counts.sum().item()
        if total_votes == 0:
            print(f"    Layer {layer_idx}: WARNING - No votes collected, returning unpruned weights")
            return self.weight
            
        _, idx_final = counts.topk(K, largest=True)
        mask_final = torch.ones(num_elements, device=self.dev)
        mask_final[idx_final] = 0.0
        mask_final = mask_final.view(self.rows, self.columns)

        return self.weight * mask_final

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential(model, args, dev, logger, inps):
    """Only prune using early unstable timesteps (inverse test)."""
    timings = {
        "L": int(model.seqlen), 
        "nsamples": int(args.nsamples),
        "stability_threshold": 0.85,
        "min_stable_steps": 3,
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }

    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning (only early)...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)
        ssm = SparseSSM(A_log, model.seqlen,
                       stability_threshold=getattr(args, 'stability_threshold', 0.85),
                       min_stable_steps=3)
        outs = torch.zeros_like(inps)

        t0 = perf_counter()
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
                ssm.add_batch(act.unsqueeze(0))
                layer.mixer.h = []
        calib_s = perf_counter() - t0

        t1 = perf_counter()
        A_log = ssm.prune(args.sparsity, layer_idx=i)
        prune_s = perf_counter() - t1

        layer.mixer.A_log = torch.nn.Parameter(A_log.cpu())
        ssm.free()

        layer = layer.to(dev)
        inps = inps.to(dev)
        outs = torch.zeros_like(inps).to(dev)
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                layer.mixer.h = []

        layer = layer.cpu()
        
        timings["layers"].append({
            "layer": i,
            "calibration_time_s": calib_s,
            "prune_time_s": prune_s,
            "stable_timestep": ssm.stable_timestep,
            "jaccard_mean": float(sum(ssm.jaccard_history) / len(ssm.jaccard_history)) if ssm.jaccard_history else None
        })
        timings["total_calib_s"] += calib_s
        timings["total_prune_s"] += prune_s
        
        del layer
        del ssm
        inps, outs = outs, inps

    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time)
    os.makedirs(out_dir, exist_ok=True)
    times_path = os.path.join(out_dir, "timings_only_early.json")
    with open(times_path, "w") as f:
        json.dump(timings, f, indent=2)
    logger.info(f"Saved timings to {times_path}")
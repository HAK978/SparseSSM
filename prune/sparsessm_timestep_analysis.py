"""
SparseSSM with Per-Timestep Mask Recording
Records masks at every timestep (or every N timesteps) for detailed analysis.
"""

import torch
import torch.nn as nn
import json
import os
import numpy as np
from time import perf_counter
from utils.model_utils import setup_logger


class SparseSSM_TimestepAnalysis:
    """
    Extended SparseSSM that records per-timestep masks for analysis.
    Saves masks every `save_every` timesteps to avoid excessive disk usage.
    """

    def __init__(self, weight, L, layer_idx=None, save_dir=None, save_every=10):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)

        # Recording config
        self.layer_idx = layer_idx
        self.save_dir = save_dir
        self.save_every = max(1, int(save_every))

        # Track indices per timestep
        self.idx_per_t = []
        self.votes_per_t = []  # Track cumulative votes over time

        # Make per-layer directory
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            self.timestep_dir = os.path.join(self.layer_dir, "timestep_masks")
            os.makedirs(self.timestep_dir, exist_ok=True)
        else:
            self.layer_dir = None
            self.timestep_dir = None

    def add_batch(self, inp):
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def _save_timestep_mask(self, t, mask_2d, cumulative_votes=None):
        """Save mask at timestep t as both indices and 2D boolean."""
        if self.timestep_dir is None:
            return

        # Save as compact boolean tensor
        mask_path = os.path.join(self.timestep_dir, f"mask_t{int(t):04d}.pt")
        torch.save(mask_2d.cpu(), mask_path)

        # Save metadata
        pruned_count = (~mask_2d).sum().item()
        kept_count = mask_2d.sum().item()

        meta = {
            "timestep": int(t),
            "shape": [self.rows, self.columns],
            "params_kept": int(kept_count),
            "params_pruned": int(pruned_count),
            "sparsity": float(pruned_count / (self.rows * self.columns)),
            "row_sparsity_mean": float((~mask_2d).float().mean(dim=1).mean().item()),
            "col_sparsity_mean": float((~mask_2d).float().mean(dim=0).mean().item()),
        }

        if cumulative_votes is not None:
            meta["cumulative_votes_mean"] = float(cumulative_votes.mean().item())
            meta["cumulative_votes_std"] = float(cumulative_votes.std().item())

        meta_path = os.path.join(self.timestep_dir, f"mask_t{int(t):04d}.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    def prune(self, sparsity):
        """
        Voting algorithm WITH per-timestep mask recording.
        Saves masks at intervals defined by save_every.
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            return self.weight
        if K >= num_elements:
            return torch.zeros_like(self.weight)

        counts = torch.zeros(num_elements, device=self.dev)
        self.idx_per_t.clear()
        self.votes_per_t.clear()

        print(f"\n{'='*70}")
        print(f"Recording per-timestep masks for Layer {self.layer_idx}")
        print(f"Total timesteps: {self.L}, Recording every {self.save_every} timesteps")
        print(f"{'='*70}")

        for t in range(self.L):
            # Compute importance at timestep t
            metric_t = (self.weight**2) * self.scaler[t]
            flat = metric_t.view(-1)
            _, idx_t = flat.topk(K, largest=False)

            # Track for overlap analysis
            self.idx_per_t.append(set(idx_t.detach().cpu().tolist()))

            # Update cumulative votes
            counts[idx_t] += 1

            # Save per-timestep mask at intervals
            if t % self.save_every == 0 or t == self.L - 1:
                # Create mask based on indices selected at THIS timestep
                mask_t = torch.ones(num_elements, device=self.dev, dtype=torch.bool)
                mask_t[idx_t] = False  # False = prune
                mask_2d = mask_t.view(self.rows, self.columns)

                # Save it
                self._save_timestep_mask(t, mask_2d, cumulative_votes=counts.clone())
                print(f"  Saved mask at t={t:4d} ({t/self.L*100:5.1f}% through sequence)")

            # Track cumulative votes for analysis
            if t % 100 == 0:
                self.votes_per_t.append(counts.clone().cpu())

        # Final mask: prune K most-voted parameters
        _, idx_final = counts.topk(K, largest=True)
        mask_final_flat = torch.ones(num_elements, device=self.dev, dtype=self.weight.dtype)
        mask_final_flat[idx_final] = 0.0

        # Save final aggregated mask
        final_mask_bool = (mask_final_flat > 0).view(self.rows, self.columns)
        final_path = os.path.join(self.layer_dir, "mask_final_bool.pt")
        torch.save(final_mask_bool.cpu(), final_path)

        # Save summary
        self._save_summary(counts, K)

        mask_final = mask_final_flat.view(self.rows, self.columns)
        return self.weight * mask_final

    def _save_summary(self, counts, K):
        """Save summary of timestep analysis."""
        if self.layer_dir is None:
            return

        summary = {
            "layer": int(self.layer_idx),
            "total_timesteps": int(self.L),
            "save_every": int(self.save_every),
            "num_masks_saved": int(self.L // self.save_every + 1),
            "K": int(K),
            "vote_statistics": {
                "mean": float(counts.mean().item()),
                "std": float(counts.std().item()),
                "min": int(counts.min().item()),
                "max": int(counts.max().item()),
            },
        }

        summary_path = os.path.join(self.layer_dir, "timestep_analysis_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential(model, args, dev, logger, inps):
    """
    Sequential pruning with per-timestep mask recording.
    WARNING: This saves many masks and uses significant disk space!
    """
    save_every = getattr(args, 'timestep_save_every', 10)  # Default: save every 10 timesteps

    logger.info(f"=== Per-Timestep Mask Recording ===")
    logger.info(f"Saving masks every {save_every} timesteps")

    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "timestep_analysis")
    os.makedirs(out_dir, exist_ok=True)

    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning with timestep recording...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)

        ssm = SparseSSM_TimestepAnalysis(
            A_log,
            model.seqlen,
            layer_idx=i,
            save_dir=out_dir,
            save_every=save_every
        )

        outs = torch.zeros_like(inps)

        # Calibration phase
        t0 = perf_counter()
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
                ssm.add_batch(act.unsqueeze(0))
                layer.mixer.h = []
        calib_s = perf_counter() - t0

        # Pruning phase (with timestep recording)
        t1 = perf_counter()
        A_log = ssm.prune(args.sparsity)
        prune_s = perf_counter() - t1

        layer.mixer.A_log = torch.nn.Parameter(A_log.cpu())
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

        logger.info(f"  Calibration: {calib_s:.2f}s, Pruning: {prune_s:.2f}s")

    logger.info(f"Saved timestep analysis to {out_dir}")

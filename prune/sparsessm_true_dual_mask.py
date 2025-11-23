"""
True Dual-Mask Pruning (2 masks only)

Tests the hypothesis: Does timestep 0 need different parameters than the rest?

Mask strategy:
- mask_0: Generated from h[0] only (initial state importance)
- mask_final: Standard SparseSSM voting on h[1:2047]

This isolates the "first timestep is special" hypothesis without the complexity
of stability timesteps or per-timestep masks.
"""

import torch
import json
import os


class SparseSSMTrueDualMask:
    """
    Generates exactly 2 masks:
    1. mask_0: For timestep 0 (based on initial state)
    2. mask_final: For timesteps 1-2047 (standard voting)
    """

    def __init__(self, weight, L, layer_idx=None, save_dir=None):
        """
        Args:
            weight: A_log parameter (D, N)
            L: Sequence length
            layer_idx: Layer number for saving
            save_dir: Where to save mask metadata
        """
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L

        # Importance scores for EACH timestep
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)

        # Metadata
        self.layer_idx = layer_idx
        self.save_dir = save_dir
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            os.makedirs(self.layer_dir, exist_ok=True)
        else:
            self.layer_dir = None

    def add_batch(self, inp):
        """
        Accumulate calibration data.

        Args:
            inp: Hidden states h[t] for all timesteps
                 Shape: (1, L, D, N) or (L, D, N)
        """
        if inp.ndim == 4:
            inp = inp[0]  # Remove batch dimension if present

        tmp = 1  # Single batch
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        # Add squared hidden states
        # inp has shape (L, D, N), scaler has shape (L, D, N)
        self.scaler += inp ** 2

    def prune_true_dual(self, sparsity):
        """
        Generate exactly 2 masks:
        1. mask_0: From timestep 0 only
        2. mask_final: From voting on timesteps 1-2047

        Args:
            sparsity: Fraction of parameters to prune (e.g., 0.5)

        Returns:
            masks: List of 2 boolean tensors [mask_0, mask_final]
            weight: UNPRUNED A_log (masks applied during forward pass)
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            # No pruning
            mask_keep_all = torch.ones(self.rows, self.columns, device=self.dev, dtype=torch.bool)
            if self.layer_dir:
                self._save_metadata(0, 0, K)
            return [mask_keep_all, mask_keep_all], self.weight

        if K >= num_elements:
            # Prune everything
            mask_prune_all = torch.zeros(self.rows, self.columns, device=self.dev, dtype=torch.bool)
            if self.layer_dir:
                self._save_metadata(0, 0, K)
            return [mask_prune_all, mask_prune_all], self.weight

        # === Mask 0: Importance at timestep 0 only ===
        metric_0 = (self.weight ** 2) * self.scaler[0]
        flat_0 = metric_0.view(-1)
        _, idx_0 = flat_0.topk(K, largest=False)

        mask_flat_0 = torch.ones(num_elements, device=self.dev)
        mask_flat_0[idx_0] = 0.0
        mask_0 = (mask_flat_0.view(self.rows, self.columns) > 0)  # Boolean

        # === Mask final: Voting on timesteps 1 to L-1 ===
        counts = torch.zeros(num_elements, device=self.dev)

        for t in range(0, self.L):  # Include timestep 0
            metric_t = (self.weight ** 2) * self.scaler[t]
            flat_t = metric_t.view(-1)
            _, idx_t = flat_t.topk(K, largest=False)
            counts[idx_t] += 1

        # Prune K most-voted elements
        _, idx_final = counts.topk(K, largest=True)
        mask_flat_final = torch.ones(num_elements, device=self.dev)
        mask_flat_final[idx_final] = 0.0
        mask_final = (mask_flat_final.view(self.rows, self.columns) > 0)  # Boolean

        # === Save metadata ===
        if self.layer_dir:
            overlap = self._compute_overlap(mask_0, mask_final, K)
            self._save_metadata(overlap, len(range(1, self.L)), K)
            self._save_masks(mask_0, mask_final)

        return [mask_0, mask_final], self.weight

    def _compute_overlap(self, mask_0, mask_final, K):
        """Compute Jaccard similarity between the two masks."""
        # Masks are boolean: True=keep, False=prune
        # We want overlap of PRUNED elements
        pruned_0 = ~mask_0
        pruned_final = ~mask_final

        intersection = (pruned_0 & pruned_final).sum().item()
        union = (pruned_0 | pruned_final).sum().item()

        jaccard = intersection / union if union > 0 else 0.0
        return jaccard

    def _save_metadata(self, overlap, voting_timesteps, K):
        """Save mask generation metadata."""
        metadata = {
            "layer": int(self.layer_idx),
            "K": int(K),
            "shape": [int(self.rows), int(self.columns)],
            "total_params": int(self.rows * self.columns),
            "sparsity": K / (self.rows * self.columns),
            "mask_0_source": "timestep_0_only",
            "mask_final_source": f"voting_on_timesteps_1_to_{voting_timesteps}",
            "jaccard_overlap": float(overlap),
        }

        path = os.path.join(self.layer_dir, "metadata.json")
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)

    def _save_masks(self, mask_0, mask_final):
        """Save both masks as tensors."""
        torch.save(mask_0.cpu(), os.path.join(self.layer_dir, "mask_0.pt"))
        torch.save(mask_final.cpu(), os.path.join(self.layer_dir, "mask_final.pt"))

    def free(self):
        """Free memory."""
        self.scaler = None
        torch.cuda.empty_cache()

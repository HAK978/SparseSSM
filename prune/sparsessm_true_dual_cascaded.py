"""
True Dual-Mask Pruning with CASCADED calibration + VOTING

Key difference from regular true_dual_mask:
- Generate mask_0 from h[0] (unpruned)
- APPLY mask_0 immediately
- Run timesteps 1-2047 with mask_0 ALREADY APPLIED
- Generate mask_final using VOTING on h[1:2047] (original SparseSSM algorithm)

This tests: Does the pruned model at t=0 affect what should be pruned at t≥1?
Uses proper voting algorithm (not averaging) for mask_final generation.
"""

import torch
import json
import os


class SparseSSMTrueDualCascaded:
    """
    Generates 2 masks in CASCADE with VOTING:
    1. mask_0: From unpruned h[0]
    2. mask_final: VOTING on h[1:2047] AFTER applying mask_0 (original SparseSSM algorithm)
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
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L

        # We'll collect h[t] dynamically, not all at once
        self.h_0_sum = torch.zeros((self.rows, self.columns), device=self.dev)  # For mask_0
        # For voting: store each timestep's h[t]² separately
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)
        self.nsamples = 0

        # Metadata
        self.layer_idx = layer_idx
        self.save_dir = save_dir
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            os.makedirs(self.layer_dir, exist_ok=True)
        else:
            self.layer_dir = None

    def add_batch_timestep_0(self, h_0):
        """
        Accumulate h[0] only (from unpruned model).

        Args:
            h_0: Hidden state at timestep 0, shape (D, N)
        """
        self.h_0_sum += h_0 ** 2
        self.nsamples += 1

    def add_batch_timesteps_rest(self, h_rest):
        """
        Accumulate h[1:2047] (from model with mask_0 applied).
        Store each timestep separately for voting algorithm.

        Args:
            h_rest: Hidden states at timesteps 1-2047, shape (L-1, B, D, N) or (L-1, D, N)
        """
        # Remove batch dimension if present
        if h_rest.ndim == 4:
            h_rest = h_rest[:, 0]  # Take first batch, now (L-1, D, N)

        # Store each timestep separately for voting
        # h_rest has shape (L-1, D, N) for timesteps 1 to L-1
        self.scaler[1:] += h_rest ** 2

    def prune_cascaded(self, sparsity):
        """
        Generate 2 masks in cascade:
        1. mask_0 from h[0] (collected from unpruned model)
        2. mask_final from h[1:2047] (collected AFTER mask_0 was applied)

        Args:
            sparsity: Fraction of parameters to prune (e.g., 0.5)

        Returns:
            masks: List of 2 boolean tensors [mask_0, mask_final]
            weight: UNPRUNED A_log (masks applied during forward pass)
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            mask_keep_all = torch.ones(self.rows, self.columns, device=self.dev, dtype=torch.bool)
            if self.layer_dir:
                self._save_metadata(0, 0, K, "no_pruning")
            return [mask_keep_all, mask_keep_all], self.weight

        if K >= num_elements:
            mask_prune_all = torch.zeros(self.rows, self.columns, device=self.dev, dtype=torch.bool)
            if self.layer_dir:
                self._save_metadata(0, 0, K, "full_pruning")
            return [mask_prune_all, mask_prune_all], self.weight

        # === Mask 0: From h[0] (unpruned) ===
        scaler_0 = self.h_0_sum / self.nsamples  # Average over samples
        metric_0 = (self.weight ** 2) * scaler_0
        flat_0 = metric_0.view(-1)
        _, idx_0 = flat_0.topk(K, largest=False)

        mask_flat_0 = torch.ones(num_elements, device=self.dev)
        mask_flat_0[idx_0] = 0.0
        mask_0 = (mask_flat_0.view(self.rows, self.columns) > 0)

        # === Mask final: VOTING on timesteps 1 to L-1 (AFTER mask_0 applied) ===
        # Normalize scaler by number of samples
        self.scaler /= self.nsamples

        # Voting: each timestep votes for K parameters to prune
        counts = torch.zeros(num_elements, device=self.dev)

        for t in range(1, self.L):  # Timesteps 1 to L-1
            metric_t = (self.weight ** 2) * self.scaler[t]
            flat_t = metric_t.view(-1)
            _, idx_t = flat_t.topk(K, largest=False)  # K least important at timestep t
            counts[idx_t] += 1  # Vote for these parameters to be pruned

        # Prune K parameters with most votes
        _, idx_final = counts.topk(K, largest=True)
        mask_flat_final = torch.ones(num_elements, device=self.dev)
        mask_flat_final[idx_final] = 0.0
        mask_final = (mask_flat_final.view(self.rows, self.columns) > 0)

        # === Save metadata ===
        if self.layer_dir:
            overlap = self._compute_overlap(mask_0, mask_final, K)
            self._save_metadata(overlap, self.L - 1, K, "cascaded")
            self._save_masks(mask_0, mask_final)

        return [mask_0, mask_final], self.weight

    def _compute_overlap(self, mask_0, mask_final, K):
        """Compute Jaccard similarity between the two masks."""
        pruned_0 = ~mask_0
        pruned_final = ~mask_final

        intersection = (pruned_0 & pruned_final).sum().item()
        union = (pruned_0 | pruned_final).sum().item()

        jaccard = intersection / union if union > 0 else 0.0
        return jaccard

    def _save_metadata(self, overlap, voting_timesteps, K, method):
        """Save mask generation metadata."""
        metadata = {
            "layer": int(self.layer_idx),
            "K": int(K),
            "shape": [int(self.rows), int(self.columns)],
            "total_params": int(self.rows * self.columns),
            "sparsity": K / (self.rows * self.columns),
            "method": method,
            "mask_0_source": "timestep_0_unpruned",
            "mask_final_source": f"voting_on_timesteps_1_to_{voting_timesteps}_with_mask0_applied",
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
        self.h_0_sum = None
        self.scaler = None
        torch.cuda.empty_cache()

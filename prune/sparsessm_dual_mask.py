"""
Dual-Mask Dynamic Pruning for SparseSSM

Generates separate masks for each timestep before stability,
then uses a single stable mask for all remaining timesteps.

Key difference from standard SparseSSM:
- Standard: One mask from voting across all timesteps
- Dual-mask: One mask per early timestep, frozen mask after stability
"""

import torch
import torch.nn as nn
import json
import os


class SparseSSMDualMask:
    """
    Dual-mask pruning: Generate timestep-specific masks before stability,
    then use stable mask for remaining timesteps.
    """

    def __init__(self, weight, L, layer_idx=None, save_dir=None):
        """
        Args:
            weight: A_log parameter to prune (shape: D, N)
            L: Sequence length (typically 2048)
            layer_idx: Layer index for saving
            save_dir: Directory to save masks
        """
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]  # D = d_inner (e.g., 2048)
        self.columns = weight.shape[1]  # N = d_state (e.g., 16)
        self.dev = weight.device
        self.L = L

        # Importance scores: (L, D, N)
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)

        # Metadata
        self.layer_idx = layer_idx
        self.save_dir = save_dir

        # Create layer directory for saving
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            os.makedirs(self.layer_dir, exist_ok=True)
        else:
            self.layer_dir = None

    def add_batch(self, inp):
        """
        Accumulate importance scores during calibration.

        Args:
            inp: Hidden states that interact with A_log
        """
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def prune_per_timestep(self, sparsity, t_stable):
        """
        Generate separate mask for each timestep up to and including t_stable.

        Args:
            sparsity: Fraction of elements to prune (e.g., 0.5 for 50%)
            t_stable: Timestep where stability is reached

        Returns:
            masks: List of (t_stable+1) masks, each shape (rows, columns)
            weight_unpruned: Original weight (kept unpruned for dynamic masking)
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            # No pruning
            identity_mask = torch.ones((self.rows, self.columns),
                                      device=self.dev, dtype=torch.bool)
            return [identity_mask] * (t_stable + 1), self.weight

        if K >= num_elements:
            # Prune everything
            zero_mask = torch.zeros((self.rows, self.columns),
                                   device=self.dev, dtype=torch.bool)
            return [zero_mask] * (t_stable + 1), self.weight * 0.0

        masks = []
        mask_info = []

        # Generate one mask per timestep up to t_stable (inclusive)
        for t in range(t_stable + 1):
            # Calculate importance metric at this specific timestep
            metric_t = (self.weight ** 2) * self.scaler[t]
            flat = metric_t.view(-1)

            # Find K least important elements at timestep t
            _, idx_t = flat.topk(K, largest=False)

            # Create mask: 1 for kept, 0 for pruned
            mask_flat = torch.ones(num_elements, device=self.dev, dtype=torch.float32)
            mask_flat[idx_t] = 0.0

            # Reshape and convert to boolean
            mask_2d = mask_flat.view(self.rows, self.columns)
            mask_bool = (mask_2d > 0)

            masks.append(mask_bool)

            # Track statistics
            num_pruned = K
            num_kept = num_elements - K
            actual_sparsity = num_pruned / num_elements

            mask_info.append({
                "timestep": int(t),
                "K": int(K),
                "num_pruned": int(num_pruned),
                "num_kept": int(num_kept),
                "sparsity": float(actual_sparsity)
            })

        # Save masks and metadata
        if self.layer_dir is not None:
            self._save_dual_masks(masks, t_stable, mask_info)

        # Return masks and UNPRUNED weight (important for Option B!)
        return masks, self.weight

    def _save_dual_masks(self, masks, t_stable, mask_info):
        """Save all masks to disk for analysis."""
        if self.layer_dir is None:
            return

        # Create dual_masks subdirectory
        dual_mask_dir = os.path.join(self.layer_dir, "dual_masks")
        os.makedirs(dual_mask_dir, exist_ok=True)

        # Save each mask
        for t, mask in enumerate(masks):
            mask_path = os.path.join(dual_mask_dir, f"mask_t{t:04d}.pt")
            torch.save(mask.cpu(), mask_path)

        # Save metadata
        metadata = {
            "layer_idx": int(self.layer_idx),
            "t_stable": int(t_stable),
            "num_masks": len(masks),
            "shape": [self.rows, self.columns],
            "masks": mask_info
        }

        metadata_path = os.path.join(dual_mask_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # Analyze mask overlap
        self._analyze_mask_overlap(masks, t_stable, dual_mask_dir)

    def _analyze_mask_overlap(self, masks, t_stable, save_dir):
        """
        Analyze how much masks differ from each other.
        Helps understand the value of per-timestep masking.
        """
        overlaps = []

        # Compare each mask with stable mask
        stable_mask = masks[t_stable]
        stable_set = set(stable_mask.nonzero(as_tuple=False).cpu().numpy().tobytes())

        for t, mask in enumerate(masks):
            mask_set = set(mask.nonzero(as_tuple=False).cpu().numpy().tobytes())

            intersection = len(stable_set & mask_set)
            union = len(stable_set | mask_set)
            jaccard = intersection / union if union > 0 else 0.0

            # Elements in mask_t but not in stable
            unique_to_t = len(mask_set - stable_set)
            # Elements in stable but not in mask_t
            unique_to_stable = len(stable_set - mask_set)

            overlaps.append({
                "timestep": int(t),
                "jaccard_with_stable": float(jaccard),
                "intersection": int(intersection),
                "union": int(union),
                "unique_to_timestep": int(unique_to_t),
                "unique_to_stable": int(unique_to_stable)
            })

        overlap_path = os.path.join(save_dir, "mask_overlap_analysis.json")
        with open(overlap_path, "w") as f:
            json.dump(overlaps, f, indent=2)

    def free(self):
        """Free memory."""
        self.scaler = None
        torch.cuda.empty_cache()

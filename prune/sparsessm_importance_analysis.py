"""
Dense Model Importance Analysis
Analyzes per-timestep importance WITHOUT pruning to understand pure temporal dynamics.
Records what WOULD be pruned at each timestep but never actually applies pruning.
"""

import torch
import torch.nn as nn
import json
import os
import numpy as np
from time import perf_counter
from utils.model_utils import setup_logger


class SparseSSM_ImportanceAnalysis:
    """
    Analyze importance scores WITHOUT pruning.
    Records which parameters WOULD be pruned at each timestep,
    but never actually applies pruning.

    This provides a baseline understanding of temporal dynamics
    without the confounding effect of cascading pruning.
    """

    def __init__(self, weight, L, layer_idx=None, save_dir=None):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)

        # Analysis config
        self.layer_idx = layer_idx
        self.save_dir = save_dir

        # Track per-timestep pruning candidates
        self.idx_per_t = []
        self.importance_per_t = []

        # Make per-layer directory
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            os.makedirs(self.layer_dir, exist_ok=True)
        else:
            self.layer_dir = None

    def add_batch(self, inp):
        """Accumulate squared activations (same as standard SparseSSM)"""
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def analyze(self, sparsity):
        """
        Compute per-timestep importance WITHOUT modifying weights.

        Returns:
            analysis_results: Dict containing:
                - per_timestep_candidates: Which params would be pruned at each t
                - stability_analysis: When do pruning decisions stabilize?
                - importance_statistics: Distribution of importance scores
                - parameter_consistency: Which params consistently important/unimportant
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            return {"error": "K <= 0, no pruning needed"}
        if K >= num_elements:
            return {"error": "K >= num_elements, would prune everything"}

        print(f"\n{'='*70}")
        print(f"Dense Model Importance Analysis - Layer {self.layer_idx}")
        print(f"Total timesteps: {self.L}, Sparsity: {sparsity:.2%}, K: {K}")
        print(f"{'='*70}")

        # Phase 1: Collect per-timestep importance and pruning candidates
        self.idx_per_t.clear()
        self.importance_per_t.clear()

        importance_scores_all = []

        for t in range(self.L):
            # Compute importance at timestep t (on DENSE model)
            metric_t = (self.weight**2) * self.scaler[t]
            flat = metric_t.view(-1)

            # Find K least important (what WOULD be pruned)
            importance_vals, idx_t = flat.topk(K, largest=False)

            # Track for overlap analysis
            self.idx_per_t.append(set(idx_t.detach().cpu().tolist()))
            self.importance_per_t.append(importance_vals.detach().cpu())

            # Save full importance distribution at key timesteps
            if t % 100 == 0 or t == self.L - 1:
                importance_scores_all.append({
                    "timestep": t,
                    "importance_mean": float(flat.mean().item()),
                    "importance_std": float(flat.std().item()),
                    "importance_min": float(flat.min().item()),
                    "importance_max": float(flat.max().item()),
                    "k_least_important_mean": float(importance_vals.mean().item()),
                    "k_least_important_max": float(importance_vals.max().item()),
                })

        # Phase 2: Stability analysis
        print("\nComputing stability analysis...")
        stability_analysis = self._analyze_stability(K)

        # Phase 3: Parameter consistency analysis
        print("Computing parameter consistency...")
        consistency_analysis = self._analyze_consistency(K)

        # Phase 4: Importance correlation analysis
        print("Computing importance correlation...")
        correlation_analysis = self._analyze_correlation()

        # Compile results
        analysis_results = {
            "layer": int(self.layer_idx),
            "total_timesteps": int(self.L),
            "sparsity": float(sparsity),
            "K": int(K),
            "stability_analysis": stability_analysis,
            "consistency_analysis": consistency_analysis,
            "correlation_analysis": correlation_analysis,
            "importance_distribution": importance_scores_all,
        }

        # Save analysis
        self._save_analysis(analysis_results)

        print(f"{'='*70}")
        print(f"Analysis complete for Layer {self.layer_idx}")
        print(f"Saved to: {self.layer_dir}")
        print(f"{'='*70}\n")

        return analysis_results

    def _analyze_stability(self, K):
        """
        Analyze when pruning decisions stabilize (Jaccard similarity).
        """
        if len(self.idx_per_t) < 2:
            return {"error": "Not enough timesteps"}

        jaccards = []
        for t in range(len(self.idx_per_t) - 1):
            set_t = self.idx_per_t[t]
            set_t_plus_1 = self.idx_per_t[t + 1]

            intersection = len(set_t.intersection(set_t_plus_1))
            union = len(set_t.union(set_t_plus_1))
            jaccard = intersection / union if union > 0 else 0.0
            jaccards.append(jaccard)

        # Find first stable timestep (Jaccard >= 0.85)
        stable_t = None
        for t, j in enumerate(jaccards):
            if j >= 0.85:
                stable_t = t
                break

        # Compute statistics
        stability_analysis = {
            "stable_timestep": int(stable_t) if stable_t is not None else None,
            "stable_timestep_pct": float(stable_t / self.L * 100) if stable_t is not None else None,
            "jaccard_mean": float(np.mean(jaccards)),
            "jaccard_std": float(np.std(jaccards)),
            "jaccard_min": float(np.min(jaccards)),
            "jaccard_max": float(np.max(jaccards)),
            "jaccards_sample": [float(jaccards[i]) for i in range(0, len(jaccards), max(1, len(jaccards) // 20))],
        }

        if stable_t is not None:
            print(f"  Stable at t={stable_t} ({stable_t/self.L*100:.1f}%), Jaccard={jaccards[stable_t]:.4f}")
        else:
            print(f"  Never reached stability (Jaccard < 0.85), max={np.max(jaccards):.4f}")

        return stability_analysis

    def _analyze_consistency(self, K):
        """
        Analyze which parameters are consistently important/unimportant.
        """
        # Count how many times each parameter appears in pruning candidates
        num_elements = self.rows * self.columns
        appearance_counts = torch.zeros(num_elements, dtype=torch.int32)

        for idx_set in self.idx_per_t:
            for idx in idx_set:
                appearance_counts[idx] += 1

        # Categorize parameters
        always_pruned = (appearance_counts == self.L).sum().item()  # Appears in ALL timesteps
        never_pruned = (appearance_counts == 0).sum().item()  # Appears in NO timesteps
        sometimes_pruned = num_elements - always_pruned - never_pruned

        # Distribution of appearance counts
        appearance_counts_np = appearance_counts.numpy()

        consistency_analysis = {
            "always_pruned_count": int(always_pruned),
            "always_pruned_pct": float(always_pruned / num_elements * 100),
            "never_pruned_count": int(never_pruned),
            "never_pruned_pct": float(never_pruned / num_elements * 100),
            "sometimes_pruned_count": int(sometimes_pruned),
            "sometimes_pruned_pct": float(sometimes_pruned / num_elements * 100),
            "appearance_count_mean": float(appearance_counts_np.mean()),
            "appearance_count_std": float(appearance_counts_np.std()),
            "appearance_count_median": float(np.median(appearance_counts_np)),
        }

        print(f"  Always pruned: {always_pruned} ({always_pruned/num_elements*100:.2f}%)")
        print(f"  Never pruned: {never_pruned} ({never_pruned/num_elements*100:.2f}%)")
        print(f"  Sometimes pruned: {sometimes_pruned} ({sometimes_pruned/num_elements*100:.2f}%)")

        return consistency_analysis

    def _analyze_correlation(self):
        """
        Analyze correlation between importance at consecutive timesteps.
        """
        if len(self.idx_per_t) < 2:
            return {"error": "Not enough timesteps"}

        # Measure correlation by overlap percentage
        overlaps = []
        for t in range(len(self.idx_per_t) - 1):
            set_t = self.idx_per_t[t]
            set_t_plus_1 = self.idx_per_t[t + 1]
            overlap = len(set_t.intersection(set_t_plus_1))
            overlaps.append(overlap / len(set_t))  # Fraction of t's candidates that appear at t+1

        correlation_analysis = {
            "consecutive_overlap_mean": float(np.mean(overlaps)),
            "consecutive_overlap_std": float(np.std(overlaps)),
            "consecutive_overlap_min": float(np.min(overlaps)),
            "consecutive_overlap_max": float(np.max(overlaps)),
        }

        print(f"  Consecutive overlap: {np.mean(overlaps)*100:.2f}% ± {np.std(overlaps)*100:.2f}%")

        return correlation_analysis

    def _save_analysis(self, analysis_results):
        """Save complete analysis to JSON."""
        if self.layer_dir is None:
            return

        analysis_path = os.path.join(self.layer_dir, "importance_analysis.json")
        with open(analysis_path, "w") as f:
            json.dump(analysis_results, f, indent=2)

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential(model, args, dev, logger, inps):
    """
    Sequential importance analysis on DENSE model.
    NO pruning is applied - this is pure analysis.
    """
    logger.info(f"=== Dense Model Importance Analysis ===")
    logger.info(f"Analyzing temporal dynamics WITHOUT pruning")

    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "importance_analysis")
    os.makedirs(out_dir, exist_ok=True)

    for i, layer in enumerate(model.layers):
        if not (args.minlayer <= i < args.maxlayer):
            continue

        logger.info(f"Layer {i}, Running importance analysis...")

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)

        ssm = SparseSSM_ImportanceAnalysis(
            A_log,
            model.seqlen,
            layer_idx=i,
            save_dir=out_dir
        )

        outs = torch.zeros_like(inps)

        # Calibration phase (run DENSE/UNPRUNED model)
        t0 = perf_counter()
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
                ssm.add_batch(act.unsqueeze(0))
                layer.mixer.h = []
        calib_s = perf_counter() - t0

        # Analysis phase (NO pruning applied)
        t1 = perf_counter()
        analysis_results = ssm.analyze(args.sparsity)
        analysis_s = perf_counter() - t1

        ssm.free()

        # Continue with UNPRUNED weights (just swap inputs)
        layer = layer.cpu()
        del layer
        del ssm
        inps, outs = outs, inps

        logger.info(f"  Calibration: {calib_s:.2f}s, Analysis: {analysis_s:.2f}s")

    logger.info(f"Saved importance analysis to {out_dir}")

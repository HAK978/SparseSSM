import math
import time
import torch
import torch.nn as nn
import json
import os 
import csv
import glob
import numpy as np
from time import perf_counter
from utils.model_utils import setup_logger


class SparseSSM:
    def __init__(self, weight, L,
                 layer_idx=None,
                 save_dir=None,
                 record_all_masks=False,
                 save_every=1):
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
        self.record_all_masks = record_all_masks
        self.save_every = max(1, int(save_every))

        # Track indices per timestep for overlap CSV
        self.idx_per_t = []

        # Make per-layer directory
        if self.save_dir is not None and self.layer_idx is not None:
            self.layer_dir = os.path.join(self.save_dir, f"layer{int(self.layer_idx):02d}")
            os.makedirs(self.layer_dir, exist_ok=True)
        else:
            self.layer_dir = None

    def add_batch(self, inp):
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def _save_mask_indices(self, t, idx_flat, K):
        """Save per-timestep mask indices."""
        if self.layer_dir is None:
            return
        payload = {
            "t": int(t),
            "K": int(K),
            "rows": int(self.rows),
            "cols": int(self.columns),
            "indices": idx_flat.detach().cpu().tolist(),
        }
        path = os.path.join(self.layer_dir, f"mask_t{int(t):04d}.json")
        with open(path, "w") as f:
            json.dump(payload, f)

    def _save_final_mask(self, mask_final_flat, K):
        """Save final mask as indices AND as tensor."""
        if self.layer_dir is None:
            return
        
        # Save as indices (compact)
        pruned_idx = (mask_final_flat == 0).nonzero().view(-1).detach().cpu()
        payload = {
            "t": "final",
            "K": int(K),
            "rows": int(self.rows),
            "cols": int(self.columns),
            "indices": pruned_idx.tolist(),
        }
        with open(os.path.join(self.layer_dir, "mask_final.json"), "w") as f:
            json.dump(payload, f)
        
        # Save as tensor (for easy loading/visualization)
        keep_mask_bool = (mask_final_flat.view(self.rows, self.columns) > 0)
        torch.save(keep_mask_bool.cpu(), os.path.join(self.layer_dir, "mask_final_bool.pt"))
        
        # NEW: Save spatial statistics
        self._analyze_mask_structure(keep_mask_bool.cpu(), K)

    def _analyze_mask_structure(self, mask_2d, K):
        """Analyze spatial structure of the final mask."""
        if self.layer_dir is None:
            return
        
        mask_np = mask_2d.numpy().astype(float)  # 1=keep, 0=prune
        
        # Row-wise density (how sparse is each row?)
        row_density = mask_np.mean(axis=1)  # (D,)
        
        # Column-wise density (how sparse is each column?)
        col_density = mask_np.mean(axis=0)  # (N,)
        
        # Overall statistics
        stats = {
            "layer": int(self.layer_idx),
            "K": int(K),
            "shape": [int(self.rows), int(self.columns)],
            "total_params": int(self.rows * self.columns),
            "params_kept": int(mask_2d.sum().item()),
            "params_pruned": int((~mask_2d).sum().item()),
            "sparsity": float((~mask_2d).float().mean().item()),
            
            # Row statistics
            "row_density_mean": float(row_density.mean()),
            "row_density_std": float(row_density.std()),
            "row_density_min": float(row_density.min()),
            "row_density_max": float(row_density.max()),
            "rows_fully_pruned": int((row_density == 0).sum()),
            "rows_fully_kept": int((row_density == 1).sum()),
            
            # Column statistics
            "col_density_mean": float(col_density.mean()),
            "col_density_std": float(col_density.std()),
            "col_density_min": float(col_density.min()),
            "col_density_max": float(col_density.max()),
            "cols_fully_pruned": int((col_density == 0).sum()),
            "cols_fully_kept": int((col_density == 1).sum()),
        }
        
        # FIXED: Save to layer_dir (per-layer subdirectory)
        with open(os.path.join(self.layer_dir, "mask_structure.json"), "w") as f:
            json.dump(stats, f, indent=2)
        
        # Save detailed density arrays
        np.save(os.path.join(self.layer_dir, "row_density.npy"), row_density)
        np.save(os.path.join(self.layer_dir, "col_density.npy"), col_density)

    def _save_overlap_csv(self, layer_idx: int, K: int):
        """Generate overlap CSV comparing consecutive timesteps."""
        if not (self.idx_per_t and self.save_dir):
            return
        
        # Save to main overlap dir (not layer subdir) for analyze_overlap.py compatibility
        path = os.path.join(self.save_dir, f"overlap_layer_{layer_idx}.csv")
        
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "t_plus_1", "K", "intersection", "union", "jaccard", "intersection_rate"])
            
            for t in range(len(self.idx_per_t) - 1):
                a = self.idx_per_t[t]
                b = self.idx_per_t[t + 1]
                inter = len(a.intersection(b))
                union = len(a.union(b))
                jacc = (inter / union) if union > 0 else 0.0
                inter_rate = (inter / K) if K > 0 else 0.0
                w.writerow([t, t + 1, K, inter, union, jacc, inter_rate])

    def prune(self, sparsity):
        """
        Voting algorithm with:
        - Per-timestep overlap tracking
        - Per-timestep mask saving (optional)
        - Final mask saving with spatial analysis
        """
        num_elements = self.rows * self.columns
        K = int(round(sparsity * num_elements))

        if K <= 0:
            if self.layer_dir is not None:
                self._save_final_mask(torch.ones(num_elements, device=self.dev, dtype=self.weight.dtype), 0)
            return self.weight
        if K >= num_elements:
            final = torch.zeros_like(self.weight)
            if self.layer_dir is not None:
                self._save_final_mask(torch.zeros(num_elements, device=self.dev, dtype=self.weight.dtype), K)
            return final

        counts = torch.zeros(num_elements, device=self.dev)
        self.idx_per_t.clear()

        for t in range(self.L):
            metric_t = (self.weight**2) * self.scaler[t]
            flat = metric_t.view(-1)
            _, idx_t = flat.topk(K, largest=False)

            # Track for overlap analysis
            self.idx_per_t.append(set(idx_t.detach().cpu().tolist()))

            # Optionally save per-timestep mask
            if self.record_all_masks and (t % self.save_every == 0):
                self._save_mask_indices(t, idx_t, K)

            counts[idx_t] += 1

        # Final mask: prune K most-voted parameters
        _, idx_final = counts.topk(K, largest=True)
        mask_final_flat = torch.ones(num_elements, device=self.dev, dtype=self.weight.dtype)
        mask_final_flat[idx_final] = 0.0

        # Save final mask with spatial analysis
        self._save_final_mask(mask_final_flat, K)
        
        # Save overlap CSV
        if self.layer_idx is not None:
            self._save_overlap_csv(self.layer_idx, K)

        mask_final = mask_final_flat.view(self.rows, self.columns)
        return self.weight * mask_final

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential(model, args, dev, logger, inps):
    timings = {
        "L": int(model.seqlen),
        "nsamples": int(args.nsamples),
        "layers": [],
        "total_calib_s": 0.0,
        "total_prune_s": 0.0,
    }
    out_dir = os.path.join(args.base_dir, args.experiment_name, args.run_time, "overlap")
    os.makedirs(out_dir, exist_ok=True)

    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)
        ssm = SparseSSM(
            A_log, model.seqlen,
            layer_idx=i,
            save_dir=out_dir,
            record_all_masks=False,   # Set True to save all timestep masks (uses lots of disk)
            save_every=100            # If True, save every 100th timestep
        )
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
        A_log = ssm.prune(args.sparsity)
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
        del layer
        del ssm
        inps, outs = outs, inps

        timings["layers"].append({"layer": i, "calibration_time_s": calib_s, "prune_time_s": prune_s})
        timings["total_calib_s"] += calib_s
        timings["total_prune_s"] += prune_s

    times_path = os.path.join(args.base_dir, args.experiment_name, args.run_time, "timings.json")
    with open(times_path, "w") as f:
        json.dump(timings, f, indent=2)

    # Generate summaries
    try:
        from prune.sparsessm_mask import write_layer_summary
        write_layer_summary(
            overlap_dir=out_dir,
            timings_path=times_path,
            logger=logger
        )
    except Exception as e:
        logger.warning(f"write_layer_summary failed: {e}")


def write_layer_summary(overlap_dir: str, timings_path: str, logger=None):
    """
    Summarize overlap CSVs into layer_summary.csv and overlap_outliers.csv.
    Also aggregate spatial structure statistics.
    """
    run_dir = os.path.dirname(timings_path)
    summary_path = os.path.join(run_dir, "layer_summary.csv")
    outliers_path = os.path.join(run_dir, "overlap_outliers.csv")
    structure_path = os.path.join(run_dir, "mask_structure_summary.csv")

    csv_files = sorted(glob.glob(os.path.join(overlap_dir, "overlap_layer_*.csv")))
    if not csv_files:
        if logger: logger.warning(f"No overlap CSVs found in {overlap_dir}")
        return

    rows_summary = []
    rows_outliers = []
    rows_structure = []

    for fpath in csv_files:
        base = os.path.basename(fpath)
        try:
            layer_id = int(base.split("_")[-1].split(".")[0])
        except Exception:
            layer_id = -1

        # Load overlap CSV
        data = []
        with open(fpath, "r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                j = float(r["jaccard"])
                ir = float(r.get("intersection_rate", 0.0))
                inter = int(r["intersection"])
                union = int(r["union"])
                t = int(r["t"])
                tp1 = int(r["t_plus_1"])
                data.append((t, tp1, j, ir, inter, union))

        if not data:
            continue

        arr = np.array(data, dtype=float)
        jacc = arr[:, 2]
        irate = arr[:, 3]
        inter = arr[:, 4]
        union = arr[:, 5]
        micro_j = (inter.sum() / union.sum()) if union.sum() > 0 else float("nan")

        rows_summary.append({
            "layer": layer_id,
            "windows": len(data),
            "jaccard_mean": float(np.mean(jacc)),
            "jaccard_median": float(np.median(jacc)),
            "jaccard_min": float(np.min(jacc)),
            "jaccard_max": float(np.max(jacc)),
            "jaccard_std": float(np.std(jacc)),
            "intersection_rate_mean": float(np.mean(irate)),
            "intersection_rate_median": float(np.median(irate)),
            "micro_jaccard": float(micro_j),
        })

        # Outliers: 5 lowest and 5 highest
        k = min(5, len(data))
        idx_sorted = np.argsort(jacc)
        lows = idx_sorted[:k]
        highs = idx_sorted[-k:][::-1]
        for idx in list(lows) + list(highs):
            t, tp1, j, ir, inter_v, union_v = data[idx]
            rows_outliers.append({
                "layer": layer_id,
                "t": int(t),
                "t_plus_1": int(tp1),
                "jaccard": float(j),
                "intersection_rate": float(ir),
                "intersection": int(inter_v),
                "union": int(union_v),
            })

        # Load spatial structure stats
        layer_dir = os.path.join(overlap_dir, f"layer{layer_id:02d}")
        struct_file = os.path.join(layer_dir, "mask_structure.json")
        if os.path.isfile(struct_file):
            with open(struct_file, "r") as f:
                struct = json.load(f)
                rows_structure.append(struct)
        else:
            # Structure file doesn't exist yet - skip
            if logger:
                logger.debug(f"No mask_structure.json found for layer {layer_id}")

    # Write overlap summary
    fieldnames_sum = [
        "layer", "windows",
        "jaccard_mean", "jaccard_median", "jaccard_min", "jaccard_max", "jaccard_std",
        "intersection_rate_mean", "intersection_rate_median",
        "micro_jaccard",
    ]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_sum)
        w.writeheader()
        for r in sorted(rows_summary, key=lambda x: x["layer"]):
            w.writerow(r)

    # Write outliers
    fieldnames_out = ["layer", "t", "t_plus_1", "jaccard", "intersection_rate", "intersection", "union"]
    with open(outliers_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames_out)
        w.writeheader()
        for r in rows_outliers:
            w.writerow(r)

    # Write spatial structure summary
    if rows_structure:
        fieldnames_struct = [
            "layer", "K", "total_params", "params_kept", "params_pruned", "sparsity",
            "row_density_mean", "row_density_std", "row_density_min", "row_density_max",
            "rows_fully_pruned", "rows_fully_kept",
            "col_density_mean", "col_density_std", "col_density_min", "col_density_max",
            "cols_fully_pruned", "cols_fully_kept",
        ]
        with open(structure_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_struct)
            w.writeheader()
            for r in sorted(rows_structure, key=lambda x: x["layer"]):
                w.writerow(r)

    if logger:
        logger.info(f"Wrote {summary_path}, {outliers_path}, and {structure_path}")
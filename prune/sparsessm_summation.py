import math
import time
import torch
import torch.nn as nn
import transformers
import matplotlib.pyplot as plt

from utils.model_utils import setup_logger


class SparseSSMSum:
    def __init__(self, weight, L):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.scaler = torch.zeros(
            (self.L, self.rows, self.columns), device=self.dev
        )  # (L, D, N)

    def add_batch(self, inp):
        # * inp: (1, B, L, D, N)
        tmp = inp.shape[0]
        self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)  # (L, D, N)

    # def prune(self, sparsity):
    #     num_elements = self.rows * self.columns
    #     K = int(round(sparsity * num_elements))

    #     importance_sum = torch.zeros(num_elements, device=self.dev)

    #     for t in range(self.L):
    #         metric_t = (self.weight**2) * self.scaler[t]
    #         importance_sum += metric_t.view(-1)

    #     _, idx_final = importance_sum.topk(K, largest=False)
    #     mask_final = torch.ones(num_elements, device=self.dev)
    #     mask_final[idx_final] = 0.0
    #     mask_final = mask_final.view(self.rows, self.columns)

    #     return self.weight * mask_final
    def prune(self, sparsity: float):
        # total elements and how many to prune
        numel = self.rows * self.columns
        K = int(round(sparsity * numel))

        if K <= 0:
            return self.weight
        if K >= numel:
            return torch.zeros_like(self.weight)

        # ---- vectorized, numerically-stable aggregation ----
        # sum importance over time in one pass (L, D, N) -> (D, N)
        scaler_sum = self.scaler.float().sum(dim=0)              # (D, N)
        w2 = self.weight.float().pow(2)                          # (D, N)
        scores = (w2 * scaler_sum).view(-1)                      # (D*N,)

        # ---- build mask efficiently ----
        if K <= numel // 2:
            # prune the K smallest
            _, idx_prune = torch.topk(scores, K, largest=False)
            mask_flat = torch.ones(numel, device=self.dev, dtype=self.weight.dtype)
            mask_flat[idx_prune] = 0
        else:
            # keep the (numel - K) largest
            keep = numel - K
            _, idx_keep = torch.topk(scores, keep, largest=True)
            mask_flat = torch.zeros(numel, device=self.dev, dtype=self.weight.dtype)
            mask_flat[idx_keep] = 1

        mask = mask_flat.view(self.rows, self.columns)
        return (self.weight * mask).to(self.weight.dtype)



    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()


def ts_sequential_sum(model, args, dev, logger, inps):
    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)
        ssm = SparseSSMSum(A_log, model.seqlen)
        outs = torch.zeros_like(inps)
        with torch.no_grad():
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0))
                act = torch.stack(layer.mixer.h[0 : model.seqlen], dim=1)
                ssm.add_batch(act.unsqueeze(0))
                layer.mixer.h = []

        A_log = ssm.prune(args.sparsity)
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
def ts_sequential(model, args, dev, logger, inps):
    """Summation-based importance aggregation across timesteps."""
    return ts_sequential_sum(model, args, dev, logger, inps)
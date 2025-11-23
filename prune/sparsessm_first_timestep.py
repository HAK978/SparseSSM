import torch
import torch.nn as nn
from utils.model_utils import setup_logger

class SparseSSM_FirstT:
    """Uses only the first timestep (t=0) importance for pruning."""
    def __init__(self, weight, L):
        self.weight = weight
        self.nsamples = 0
        self.rows = weight.shape[0]
        self.columns = weight.shape[1]
        self.dev = weight.device
        self.L = L
        self.scaler = torch.zeros((self.L, self.rows, self.columns), device=self.dev)

    def add_batch(self, inp):
        tmp = inp.shape[0]
        if self.nsamples > 0:
            self.scaler *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler += torch.sum(inp[0] ** 2, dim=0)

    def prune(self, sparsity):
        numel = self.rows * self.columns
        K = int(round(sparsity * numel))

        if K <= 0:
            return self.weight
        if K >= numel:
            return torch.zeros_like(self.weight)

        # CRITICAL: Only use t=0 importance
        metric_t0 = (self.weight**2) * self.scaler[0]  # First timestep only!
        flat = metric_t0.view(-1)
        _, idx_prune = flat.topk(K, largest=False)

        mask = torch.ones_like(flat)
        mask[idx_prune] = 0
        return (self.weight * mask.view(self.rows, self.columns)).to(self.weight.dtype)

    def free(self):
        self.scaler = None
        torch.cuda.empty_cache()

def ts_sequential_first_t(model, args, dev, logger, inps):
    for i, layer in enumerate(model.layers):
        logger.info(f"Layer {i}, Pruning with first-timestep mask...")
        if not (args.minlayer <= i < args.maxlayer):
            continue

        layer = layer.to(dev)
        A_log = layer.mixer.A_log.to(dev)
        ssm = SparseSSM_FirstT(A_log, model.seqlen)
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
def ts_sequential(model, args, dev, logger, inps):
    """Use first timestep mask for pruning."""
    return ts_sequential_first_t(model, args, dev, logger, inps)
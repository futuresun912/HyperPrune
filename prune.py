"""
Full 32-layer HyperPrune-V5 end-to-end pipeline.

V5 / M1 configuration (winner of component + multilayer ablations):
  - raw weight groups + per-component activation norms as hypernet input
  - no z-score normalization
  - no embeddings (M1) or layer embedding only (M2)
  - supervised Wanda-imitation pretraining on all 32 layers jointly
  - reconstruction fine-tuning (stochastic row sampling, per-layer visit)
  - fixed tau = 0.5
  - soft Gumbel-softmax, no STE

Pipeline:
  1. Load LLaMA-2-7B + calibration data
  2. Propagate through all layers with Wanda pruning; at each layer snapshot:
       - target pattern indices (from Wanda mask)
       - per-component activation norms
       - per-sample precomputed inputs x and dense_out y (for FT)
       - Wanda baseline reconstruction loss
     (Original weights are saved beforehand so we can restore them.)
  3. Also save the Wanda-pruned model (side-product, used as baseline).
  4. Restore original weights for all layers.
  5. Train shared V5 hypernet (supervised + reconstruction FT).
  6. Apply V5 hard masks to all layers; save the V5-pruned model.
  7. Run WikiText-2 PPL evaluation on:
       - dense model
       - Wanda-pruned model
       - V5-pruned model

Usage:
    PYTHONUNBUFFERED=1 python scripts/run_v5_pruning.py \
        --config configs/v5_m1_7b.yaml 2>&1 | tee outputs/v5_m1/run.log
"""

import os, sys, time, math, copy, gc, json, random, argparse, glob

# Make sibling packages (data/, models/, utils/, vendor/) importable when
# this file is invoked as a script.
_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

# SparseGPT prior support: prefer the bundled vendor copy under
# ``hyperprune/vendor/sparsegpt.py``; allow override via WANDA_PATH for users
# who already have the upstream Wanda / SparseGPT repo cloned.
_WANDA_PATH = os.environ.get("WANDA_PATH", os.path.join(_PKG_ROOT, "vendor"))
if os.path.isdir(_WANDA_PATH) and _WANDA_PATH not in sys.path:
    sys.path.insert(0, _WANDA_PATH)
# When using the bundled copy the import path is just `sparsegpt`; the
# upstream Wanda layout exposes it as `lib.sparsegpt`.  Both are tried at
# import sites.

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import combinations
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.calibration import get_loaders
from models.sparse_layers import weight_to_groups
from utils.layer_wrapper import (
    prepare_calibration_input, get_llama_linears, check_sparsity,
    eval_ppl_layerwise, COMP_MAP,
    kwargs_to_device, collect_component_inputs,
)
from torch.utils.checkpoint import checkpoint as grad_checkpoint


DEVICE = torch.device("cuda")


def _offload_list_of_dicts_to_disk(lst, tmp_dir, name):
    """Serialize each list element (dict of CPU tensors) to its own .pt file
    and clear the list in place. Returns the list of file paths for reload.
    Frees the CPU memory held by the tensors (critical on large models where
    CPU RAM is the bottleneck during model.save_pretrained)."""
    os.makedirs(tmp_dir, exist_ok=True)
    paths = []
    for i, d in enumerate(lst):
        p = os.path.join(tmp_dir, f"{name}_{i:03d}.pt")
        torch.save(d, p)
        paths.append(p)
    lst.clear()
    gc.collect()
    return paths


def _reload_list_of_dicts_from_disk(paths, remove_after=True):
    lst = []
    for p in paths:
        lst.append(torch.load(p, map_location="cpu", weights_only=False))
        if remove_after:
            try:
                os.remove(p)
            except OSError:
                pass
    return lst


def _fix_generation_config(model):
    if hasattr(model, 'generation_config'):
        model.generation_config.temperature = 1.0
        model.generation_config.top_p = 1.0
        model.generation_config.do_sample = False


def obs_compensate(W, prune_mask, H, blocksize=128, percdamp=0.01):
    """Apply OBS weight compensation for a given pruning mask.

    Args:
        W: weight tensor [out_dim, in_dim] (float, on GPU)
        prune_mask: bool tensor [out_dim, in_dim], True = PRUNE (zero out)
        H: Hessian matrix [in_dim, in_dim] (float, on GPU)
        blocksize: OBS block size
        percdamp: damping factor

    Returns:
        W_comp: compensated weight tensor (pruned + adjusted kept weights)
    """
    W = W.clone().float()
    rows, cols = W.shape
    dev = W.device

    dead = torch.diag(H) == 0
    H = H.clone()
    H[dead, dead] = 1
    W[:, dead] = 0

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(cols, device=dev)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    Hinv = torch.linalg.cholesky(H, upper=True)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        mask1 = prune_mask[:, i1:i2]

        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    return W


# ---------------------------------------------------------------------------
# V5 Hypernet (raw weights + activation norms, optional embeddings)
# ---------------------------------------------------------------------------
class V5HyperNet(nn.Module):
    """
    V5 hypernetwork for 2:4 mask generation.

    Input per weight group (default 8 dims): [w(4), norms(4)].
    Optional extra features (each adds 1 dim):
      use_row_pos     — normalized row position (row_idx / out_dim),
                        so the hypernet can distinguish "which row" within
                        a weight matrix. Breaks symmetry between groups that
                        have identical (weight, norm) statistics.
      use_hessian_diag — SparseGPT-style importance proxy per group:
                        mean( w_i^2 * norm_i^2 )  over the 4 elements.
                        This is the "squared Wanda" importance that
                        approximates the OBS criterion  W^2 / (H^-1)_diag.
    """

    def __init__(self, num_layers=32, m=4, n=2, hidden_dim=256, emb_dim=64,
                 use_layer_emb=False, use_comp_emb=False,
                 use_row_pos=False, use_hessian_diag=False,
                 use_saliency_scores=False):
        super().__init__()
        self.m = m
        self.use_layer_emb = use_layer_emb
        self.use_comp_emb = use_comp_emb
        self.use_row_pos = use_row_pos
        self.use_hessian_diag = use_hessian_diag
        self.use_saliency_scores = use_saliency_scores

        patterns = []
        for positions in combinations(range(m), n):
            p = [0.0] * m
            for pos in positions:
                p[pos] = 1.0
            patterns.append(p)
        self.num_patterns = len(patterns)
        self.register_buffer("patterns", torch.tensor(patterns, dtype=torch.float32))

        if use_layer_emb:
            self.layer_embeddings = nn.Embedding(num_layers, emb_dim)
        if use_comp_emb:
            self.comp_embeddings = nn.Embedding(7, emb_dim)

        input_dim = m + m  # raw weights + activation norms
        if use_layer_emb:
            input_dim += emb_dim
        if use_comp_emb:
            input_dim += emb_dim
        if use_row_pos:
            input_dim += 1
        if use_hessian_diag:
            input_dim += 1
        if use_saliency_scores:
            input_dim += self.num_patterns

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, self.num_patterns),
        )
        self._init_weights()

    def _init_weights(self):
        if self.use_layer_emb:
            nn.init.normal_(self.layer_embeddings.weight, mean=0, std=0.1)
        if self.use_comp_emb:
            nn.init.normal_(self.comp_embeddings.weight, mean=0, std=0.1)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def get_logits(self, w_groups, layer_idx, comp_idx, inp_norms_group,
                   prior_bias=None, row_pos=None, hessian_diag=None,
                   saliency_scores=None, groups_per_row=None):
        N = w_groups.shape[0]
        device = w_groups.device
        parts = [w_groups, inp_norms_group]
        if self.use_layer_emb:
            parts.append(self.layer_embeddings(
                torch.tensor(layer_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_comp_emb:
            parts.append(self.comp_embeddings(
                torch.tensor(comp_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_row_pos and row_pos is not None:
            parts.append(row_pos)                          # [N, 1]
        if self.use_hessian_diag and hessian_diag is not None:
            parts.append(hessian_diag)                     # [N, 1]
        if self.use_saliency_scores and saliency_scores is not None:
            parts.append(saliency_scores)                  # [N, num_patterns]
        out = self.mlp(torch.cat(parts, dim=-1))
        if prior_bias is not None:
            out = out + prior_bias
        return out

    def get_mask(self, w_groups, layer_idx, comp_idx, tau, inp_norms_group,
                 hard=False, prior_bias=None,
                 row_pos=None, hessian_diag=None,
                 saliency_scores=None, groups_per_row=None):
        logits = self.get_logits(
            w_groups, layer_idx, comp_idx, inp_norms_group,
            prior_bias=prior_bias, row_pos=row_pos, hessian_diag=hessian_diag,
            saliency_scores=saliency_scores,
            groups_per_row=groups_per_row)
        z = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        return z @ self.patterns


class V5CNNHyperNet(nn.Module):
    """CNN-based hypernetwork: 1D convolutions along the groups_per_row
    dimension to capture spatial correlations between adjacent weight groups
    within the same output row."""

    def __init__(self, num_layers=32, m=4, n=2, channels=96, kernel_size=7,
                 use_layer_emb=False, use_comp_emb=False, emb_dim=64,
                 use_row_pos=False, use_hessian_diag=False,
                 use_saliency_scores=False,
                 hidden_dim=256):
        super().__init__()
        self.m = m
        self.channels = channels
        self.use_layer_emb = use_layer_emb
        self.use_comp_emb = use_comp_emb
        self.use_row_pos = use_row_pos
        self.use_hessian_diag = use_hessian_diag
        self.use_saliency_scores = use_saliency_scores

        patterns = []
        for positions in combinations(range(m), n):
            p = [0.0] * m
            for pos in positions:
                p[pos] = 1.0
            patterns.append(p)
        self.num_patterns = len(patterns)
        self.register_buffer("patterns", torch.tensor(patterns, dtype=torch.float32))

        if use_layer_emb:
            self.layer_embeddings = nn.Embedding(num_layers, emb_dim)
        if use_comp_emb:
            self.comp_embeddings = nn.Embedding(7, emb_dim)

        input_channels = m + m
        if use_layer_emb:
            input_channels += emb_dim
        if use_comp_emb:
            input_channels += emb_dim
        if use_row_pos:
            input_channels += 1
        if use_hessian_diag:
            input_channels += 1
        if use_saliency_scores:
            input_channels += self.num_patterns

        pad = kernel_size // 2
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_channels, channels, kernel_size, padding=pad),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.SiLU(),
            nn.Conv1d(channels, self.num_patterns, 1),
        )
        self._init_weights()

    def _init_weights(self):
        if self.use_layer_emb:
            nn.init.normal_(self.layer_embeddings.weight, mean=0, std=0.1)
        if self.use_comp_emb:
            nn.init.normal_(self.comp_embeddings.weight, mean=0, std=0.1)
        for m in self.conv_layers:
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _reshape_to_rows(self, flat_features, groups_per_row):
        N, C = flat_features.shape
        if groups_per_row is None or groups_per_row <= 1 or N % groups_per_row != 0:
            return flat_features.unsqueeze(2)
        num_rows = N // groups_per_row
        return flat_features.view(num_rows, groups_per_row, C).permute(0, 2, 1)

    def get_logits(self, w_groups, layer_idx, comp_idx, inp_norms_group,
                   prior_bias=None, row_pos=None, hessian_diag=None,
                   saliency_scores=None, groups_per_row=None):
        N = w_groups.shape[0]
        device = w_groups.device
        parts = [w_groups, inp_norms_group]
        if self.use_layer_emb:
            parts.append(self.layer_embeddings(
                torch.tensor(layer_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_comp_emb:
            parts.append(self.comp_embeddings(
                torch.tensor(comp_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_row_pos and row_pos is not None:
            parts.append(row_pos)
        if self.use_hessian_diag and hessian_diag is not None:
            parts.append(hessian_diag)
        if self.use_saliency_scores and saliency_scores is not None:
            parts.append(saliency_scores)
        x = torch.cat(parts, dim=-1)

        x_3d = self._reshape_to_rows(x, groups_per_row)
        out_3d = self.conv_layers(x_3d)
        out = out_3d.permute(0, 2, 1).reshape(N, self.num_patterns)

        if prior_bias is not None:
            out = out + prior_bias
        return out

    def get_mask(self, w_groups, layer_idx, comp_idx, tau, inp_norms_group,
                 hard=False, prior_bias=None,
                 row_pos=None, hessian_diag=None,
                 saliency_scores=None, groups_per_row=None):
        logits = self.get_logits(
            w_groups, layer_idx, comp_idx, inp_norms_group,
            prior_bias=prior_bias, row_pos=row_pos, hessian_diag=hessian_diag,
            saliency_scores=saliency_scores,
            groups_per_row=groups_per_row)
        z = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        return z @ self.patterns


class V5CNN2DHyperNet(nn.Module):
    """2D CNN hypernetwork: Conv2d over the [num_rows, groups_per_row] grid.

    Captures interactions along BOTH dimensions of the weight matrix:
      - column direction (groups_per_row): adjacent groups share the same
        output neuron (like V5CNNHyperNet 1D conv)
      - row direction (num_rows): adjacent output neurons (e.g., adjacent
        rows within an attention head for q/k/v_proj)

    Expects inputs laid out as [num_rows * groups_per_row, C] with groups
    ordered as row-major. Stage B cascade FT already provides this layout
    for contiguous row slices. Stage A must sample CONTIGUOUS rows so the
    "row neighborhood" represents real adjacency in the weight matrix.
    """

    def __init__(self, num_layers=32, m=4, n=2, channels=85, kernel_size=3,
                 use_layer_emb=False, use_comp_emb=False, emb_dim=64,
                 use_row_pos=False, use_hessian_diag=False,
                 use_saliency_scores=False,
                 hidden_dim=256):
        super().__init__()
        self.m = m
        self.channels = channels
        self.kernel_size = kernel_size
        self.use_layer_emb = use_layer_emb
        self.use_comp_emb = use_comp_emb
        self.use_row_pos = use_row_pos
        self.use_hessian_diag = use_hessian_diag
        self.use_saliency_scores = use_saliency_scores
        # Tag used by run_v5_pruning.py to branch on (2D requires contiguous rows)
        self.is_cnn2d = True

        patterns = []
        for positions in combinations(range(m), n):
            p = [0.0] * m
            for pos in positions:
                p[pos] = 1.0
            patterns.append(p)
        self.num_patterns = len(patterns)
        self.register_buffer("patterns", torch.tensor(patterns, dtype=torch.float32))

        if use_layer_emb:
            self.layer_embeddings = nn.Embedding(num_layers, emb_dim)
        if use_comp_emb:
            self.comp_embeddings = nn.Embedding(7, emb_dim)

        input_channels = m + m
        if use_layer_emb:
            input_channels += emb_dim
        if use_comp_emb:
            input_channels += emb_dim
        if use_row_pos:
            input_channels += 1
        if use_hessian_diag:
            input_channels += 1
        if use_saliency_scores:
            input_channels += self.num_patterns

        if isinstance(kernel_size, (tuple, list)):
            kh, kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            kh = kw = int(kernel_size)
        pad = (kh // 2, kw // 2)
        k_hw = (kh, kw)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, channels, k_hw, padding=pad),
            nn.SiLU(),
            nn.Conv2d(channels, channels, k_hw, padding=pad),
            nn.SiLU(),
            nn.Conv2d(channels, channels, k_hw, padding=pad),
            nn.SiLU(),
            nn.Conv2d(channels, self.num_patterns, 1),
        )
        self._init_weights()

    def _init_weights(self):
        if self.use_layer_emb:
            nn.init.normal_(self.layer_embeddings.weight, mean=0, std=0.1)
        if self.use_comp_emb:
            nn.init.normal_(self.comp_embeddings.weight, mean=0, std=0.1)
        for m in self.conv_layers:
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def get_logits(self, w_groups, layer_idx, comp_idx, inp_norms_group,
                   prior_bias=None, row_pos=None, hessian_diag=None,
                   saliency_scores=None, groups_per_row=None):
        N = w_groups.shape[0]
        device = w_groups.device
        parts = [w_groups, inp_norms_group]
        if self.use_layer_emb:
            parts.append(self.layer_embeddings(
                torch.tensor(layer_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_comp_emb:
            parts.append(self.comp_embeddings(
                torch.tensor(comp_idx, device=device)).unsqueeze(0).expand(N, -1))
        if self.use_row_pos and row_pos is not None:
            parts.append(row_pos)
        if self.use_hessian_diag and hessian_diag is not None:
            parts.append(hessian_diag)
        if self.use_saliency_scores and saliency_scores is not None:
            parts.append(saliency_scores)
        x = torch.cat(parts, dim=-1)  # [N, C]

        C = x.shape[-1]
        if (groups_per_row is None or groups_per_row <= 1
                or N % groups_per_row != 0):
            # Fallback: pointwise (each group is a 1x1 "image")
            x_4d = x.view(N, C, 1, 1)
            out_4d = self.conv_layers(x_4d)
            out = out_4d.view(N, self.num_patterns)
        else:
            num_rows = N // groups_per_row
            # [N, C] -> [num_rows, gpr, C] -> [1, C, num_rows, gpr]
            x_4d = x.view(num_rows, groups_per_row, C).permute(2, 0, 1).unsqueeze(0)
            out_4d = self.conv_layers(x_4d)  # [1, 6, num_rows, gpr]
            # [1, 6, num_rows, gpr] -> [num_rows, gpr, 6] -> [N, 6]
            out = out_4d.squeeze(0).permute(1, 2, 0).reshape(N, self.num_patterns)

        if prior_bias is not None:
            out = out + prior_bias
        return out

    def get_mask(self, w_groups, layer_idx, comp_idx, tau, inp_norms_group,
                 hard=False, prior_bias=None,
                 row_pos=None, hessian_diag=None,
                 saliency_scores=None, groups_per_row=None):
        logits = self.get_logits(
            w_groups, layer_idx, comp_idx, inp_norms_group,
            prior_bias=prior_bias, row_pos=row_pos, hessian_diag=hessian_diag,
            saliency_scores=saliency_scores,
            groups_per_row=groups_per_row)
        z = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        return z @ self.patterns


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _extra_feats(hypernet, w_groups, norms_group,
                  group_indices, groups_per_row, out_dim):
    """Compute optional extra features for a batch of weight groups.

    Returns a dict of keyword-args that can be unpacked into
    ``hypernet.get_logits(..., **extras)`` or ``hypernet.get_mask(..., **extras)``.

    ``group_indices`` is a 1-D int or float tensor giving the flat group
    index for each row of ``w_groups``.  Row position is derived from it:
        row_pos[i] = (group_indices[i] // groups_per_row) / out_dim

    If ``hypernet._real_hessian`` is set (a per-component [in_features] tensor),
    it is used as the hessian_diag feature instead of the OBS proxy.
    """
    extra = {"groups_per_row": groups_per_row}
    if hypernet.use_row_pos:
        extra["row_pos"] = (
            (group_indices.float() // groups_per_row) / out_dim
        ).unsqueeze(-1)
    if hypernet.use_hessian_diag:
        rhd = getattr(hypernet, '_real_hessian', None)
        if rhd is not None:
            hd_grouped = rhd.to(w_groups.device).view(-1, 4)
            col_idx = (group_indices % groups_per_row).long()
            hd_raw = hd_grouped[col_idx].mean(dim=-1, keepdim=True)
            extra["hessian_diag"] = torch.log1p(hd_raw.clamp(min=0))
        else:
            extra["hessian_diag"] = (
                w_groups.pow(2) * norms_group.pow(2)
            ).mean(dim=-1, keepdim=True)
    if getattr(hypernet, "use_saliency_scores", False):
        # For each 2:4 pattern p (rows of hypernet.patterns ∈ {0,1}^m),
        # the Wanda score is sum_j (|w_j| * ‖x_j‖) over j where p_j=1.
        # Expose these as softmax-normalized per-group pattern scores so
        # the hypernet can see Wanda's ranked preferences directly.
        sal_raw = (w_groups.abs() * norms_group) @ hypernet.patterns.t()
        extra["saliency_scores"] = F.softmax(sal_raw, dim=-1)
    return extra


def compute_wanda_masks(layer, inps, nsamples, layer_kwargs, device):
    linears = get_llama_linears(layer)
    comp_sq = {n: torch.zeros(p.weight.shape[1], device=device, dtype=torch.float32)
               for n, p in linears.items()}
    comp_cnt = {n: 0 for n in linears}
    handles = []
    for name, proj in linears.items():
        def make_hook(nm):
            def hook(module, args):
                inp = args[0].detach().float()
                if inp.dim() == 3:
                    inp = inp.reshape(-1, inp.shape[-1])
                comp_sq[nm] += inp.pow(2).sum(dim=0)
                comp_cnt[nm] += inp.shape[0]
            return hook
        handles.append(proj.register_forward_pre_hook(make_hook(name)))
    with torch.no_grad():
        for j in range(nsamples):
            layer(inps[j].unsqueeze(0).to(device),
                  **kwargs_to_device(layer_kwargs, device))
    for h in handles:
        h.remove()
    wanda_masks, comp_norms = {}, {}
    for name, proj in linears.items():
        w = proj.weight.data.float()
        norms = (comp_sq[name] / comp_cnt[name]).sqrt()
        comp_norms[name] = norms
        imp = w.abs() * norms.unsqueeze(0)
        imp_g = imp.contiguous().view(-1, 4)
        _, topk = imp_g.topk(2, dim=-1)
        mask = torch.zeros_like(imp_g)
        mask.scatter_(1, topk, 1.0)
        wanda_masks[name] = mask.view(w.shape)
    return wanda_masks, comp_norms, {}, {}


def wanda_mask_to_pattern_idx(mask_flat, patterns):
    dist = (mask_flat.unsqueeze(1) - patterns.unsqueeze(0)).abs().sum(dim=-1)
    return dist.argmin(dim=-1)


def make_grouped_norms(norms, out_dim):
    return norms.view(-1, 4).unsqueeze(0).expand(out_dim, -1, -1).reshape(-1, 4)


def compute_sparsegpt_masks(layer, inps, nsamples, layer_kwargs, device):
    """
    Compute 2:4 masks using SparseGPT (Hessian-based OBS pruning), then
    discard SparseGPT's weight compensation. Original layer weights are
    restored. Also returns activation norms (for the V5 hypernet input),
    computed in a separate pass with the original weights.

    The SparseGPT implementation is bundled under ``hyperprune/vendor/`` for
    convenience.  Users who already have the upstream Wanda or SparseGPT
    repo cloned can point ``WANDA_PATH`` at it; the import below tries the
    bundled module first and falls back to the upstream layout.
    """
    try:
        # Bundled vendor copy (default).
        from sparsegpt import SparseGPT
    except ImportError:
        try:
            # Upstream Wanda layout: <wanda_repo>/lib/sparsegpt.py.
            from lib.sparsegpt import SparseGPT
        except ImportError as e:
            raise ImportError(
                f"Cannot import SparseGPT. Either keep the bundled "
                f"hyperprune/vendor/sparsegpt.py in place, or set "
                f"WANDA_PATH to a directory that exposes "
                f"`lib/sparsegpt.py` from the Wanda repo. ({e})")

    linears = get_llama_linears(layer)

    # Backup original weights so we can revert SparseGPT's compensation
    orig_w = {n: p.weight.data.clone() for n, p in linears.items()}

    # SparseGPT objects (one per linear) collect input Hessians via fwd hooks
    gpts = {n: SparseGPT(p) for n, p in linears.items()}
    handles = []
    for name, proj in linears.items():
        def make_hook(nm):
            def hook(_, inp, out):
                gpts[nm].add_batch(inp[0].data, out.data)
            return hook
        handles.append(proj.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        for j in range(nsamples):
            layer(inps[j].unsqueeze(0).to(device),
                  **kwargs_to_device(layer_kwargs, device))
    for h in handles:
        h.remove()

    # Extract Hessian diagonal before fasterprune destroys H
    hessian_diags = {}
    for name in linears:
        if hasattr(gpts[name], 'H') and gpts[name].H is not None:
            hessian_diags[name] = torch.diag(gpts[name].H).clone().cpu()

    # SparseGPT's fasterprune mutates proj.weight (mask + compensation)
    masks = {}
    compensated_weights = {}
    for name, proj in linears.items():
        gpts[name].fasterprune(0.5, prune_n=2, prune_m=4,
                                percdamp=0.01, blocksize=128)
        # Read mask and compensated weights from the (now-pruned) weights
        w_comp = proj.weight.data.clone()
        mask = (w_comp != 0).to(torch.float32)
        masks[name] = mask
        compensated_weights[name] = w_comp.cpu()
        gpts[name].free()

    # Restore the ORIGINAL weights — we only keep SparseGPT's mask choice,
    # not its weight compensation (per the user's instruction).
    for name, proj in linears.items():
        proj.weight.data = orig_w[name]
    del orig_w, gpts
    gc.collect()
    torch.cuda.empty_cache()

    # Activation norms via a second forward pass (now with original weights)
    comp_sq = {n: torch.zeros(p.weight.shape[1], device=device, dtype=torch.float32)
               for n, p in linears.items()}
    comp_cnt = {n: 0 for n in linears}
    handles = []
    for name, proj in linears.items():
        def make_hook(nm):
            def hook(module, args):
                inp = args[0].detach().float()
                if inp.dim() == 3:
                    inp = inp.reshape(-1, inp.shape[-1])
                comp_sq[nm] += inp.pow(2).sum(dim=0)
                comp_cnt[nm] += inp.shape[0]
            return hook
        handles.append(proj.register_forward_pre_hook(make_hook(name)))
    with torch.no_grad():
        for j in range(nsamples):
            layer(inps[j].unsqueeze(0).to(device),
                  **kwargs_to_device(layer_kwargs, device))
    for h in handles:
        h.remove()
    comp_norms = {n: (comp_sq[n] / comp_cnt[n]).sqrt() for n in linears}
    return masks, comp_norms, hessian_diags, compensated_weights


def compute_loss_weights(scheme, prior_recons, num_layers, exp_decay_tau=12.0):
    """
    Build a per-layer loss-weight vector for FT, normalized so that
    sum(weights) == num_layers (mean = 1, equivalent to uniform in average
    gradient magnitude).

    scheme:
      "uniform"        : all layers weight = 1
      "inverse_wanda"  : weight ∝ 1 / (recon + mean(recon))
                         Additive smoothing by the mean prior recon prevents
                         L0 (whose recon is ~1000× smaller than the mean) from
                         hijacking the entire gradient budget. With smoothing,
                         L0 ends up roughly 2.5–3× the L31 weight.
      "exp_decay"      : weight ∝ exp(-li / exp_decay_tau), τ default 12.
                         Smooth, depth-only, doesn't depend on recon values.
                         τ=12 gives ~12× ratio between L0 and L31.
    """
    if scheme == "uniform":
        return [1.0] * num_layers
    if scheme == "inverse_wanda":
        smoothing = sum(prior_recons) / len(prior_recons)
        raw = [1.0 / (r + smoothing) for r in prior_recons]
    elif scheme == "exp_decay":
        raw = [math.exp(-li / exp_decay_tau) for li in range(num_layers)]
    else:
        raise ValueError(f"unknown loss_weighting scheme: {scheme}")
    s = sum(raw)
    return [w * num_layers / s for w in raw]


# ---------------------------------------------------------------------------
# Layer visit: compute comp_inputs + dense_outs, run inner FT steps
# ---------------------------------------------------------------------------
def layer_visit_ft(hypernet, optimizer, layer, layer_idx, linears,
                   inps_li_cpu, layer_kwargs, comp_norms_cpu,
                   ft_nsamples, inner_steps, rows_per_step, tau, n_layers,
                   loss_weight=1.0, drop_norms_in_ft=False,
                   wanda_residual_alpha=0.0, target_idx_li=None):
    """
    Visit a layer already on GPU: precompute comp_inputs + dense_outs for
    `ft_nsamples` calibration samples, run `inner_steps` stochastic FT
    steps, return mean loss.

    `comp_norms_cpu` is a {name: fp32 CPU tensor}; moved to GPU here once
    per visit (tiny, ~10 KB per component).

    Optional flags (used by the recon-only-nopretrain variant via the
    per-layer cascade):
      drop_norms_in_ft       — zero out inp_norms_group in hypernet calls.
      wanda_residual_alpha   — add a constant α·one_hot(wanda_idx) bias to
                               the hypernet logits so Wanda is the default.
      target_idx_li          — {name: int8 tensor of wanda pattern indices}
                               for THIS layer (required when alpha>0).
    """
    comp_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_cpu.items()}

    precomp = []
    for j in range(ft_nsamples):
        inp_sample = inps_li_cpu[j].unsqueeze(0).to(DEVICE)
        comp_inputs, _ = collect_component_inputs(
            layer, inp_sample, layer_kwargs, DEVICE)
        per_x, per_dense = {}, {}
        with torch.no_grad():
            for name, proj in linears.items():
                x = comp_inputs.pop(name)
                w = proj.weight.detach().float()
                b = proj.bias.float() if proj.bias is not None else None
                dense = nn.functional.linear(x.float(), w, b).to(torch.float16)
                per_x[name] = x.contiguous()
                per_dense[name] = dense.contiguous()
        precomp.append({"x": per_x, "dense": per_dense})

    n_comp = len(linears)
    m = 4
    total_loss = 0.0

    for step in range(inner_steps):
        sample_idx = step % ft_nsamples
        px = precomp[sample_idx]["x"]
        pd = precomp[sample_idx]["dense"]

        optimizer.zero_grad()
        step_loss = 0.0

        for name, proj in linears.items():
            comp_idx = COMP_MAP[name]
            w = proj.weight.detach().float()
            x = px[name].float()
            dense_out = pd[name].float()
            norms = comp_norms_gpu[name]

            out_dim, in_dim = w.shape
            R = min(rows_per_step, out_dim)
            rs = random.randint(0, out_dim - R)
            re_ = rs + R

            w_rows = w[rs:re_]
            w_gc = w_rows.contiguous().view(-1, m)
            inp_ng = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
            if drop_norms_in_ft:
                inp_ng = torch.zeros_like(inp_ng)

            pb_chunk = None
            if (wanda_residual_alpha > 0 and target_idx_li is not None
                    and name in target_idx_li):
                gpr = in_dim // m
                wi = target_idx_li[name][rs * gpr:re_ * gpr].long().to(DEVICE)
                pb_chunk = wanda_residual_alpha * F.one_hot(wi, 6).float()

            mask_g = hypernet.get_mask(
                w_gc, layer_idx, comp_idx, tau=tau,
                inp_norms_group=inp_ng, prior_bias=pb_chunk)
            mask_r = mask_g.view(R, in_dim)
            pr = nn.functional.linear(x, (w_rows * mask_r).to(x.dtype))
            dr = dense_out[:, :, rs:re_]
            rc = nn.functional.mse_loss(pr, dr)
            cl = (rc * loss_weight) / n_comp
            cl.backward()
            step_loss += rc.item() / n_comp

            del w, x, dense_out

        optimizer.step()
        total_loss += step_loss

    # Release precomp memory before returning
    del precomp, comp_norms_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return total_loss / inner_steps


def apply_hard_masks_inplace(model, hypernet, comp_norms_cpu_all, device,
                              chunk_size=50000):
    """Apply V5 hard masks to all layers in-place, layer-in-layer-out
    (only one layer on GPU at a time)."""
    hypernet.eval()
    layers = model.model.layers
    with torch.no_grad():
        for li, layer in enumerate(layers):
            layer.to(device)
            linears = get_llama_linears(layer)
            for name, proj in linears.items():
                w = proj.weight.data.float()
                w_g = weight_to_groups(w)
                N = w_g.shape[0]
                norms_gpu = comp_norms_cpu_all[li][name].to(device)
                full_ng = make_grouped_norms(norms_gpu, w.shape[0])
                all_idx = []
                for s in range(0, N, chunk_size):
                    e = min(s + chunk_size, N)
                    logits = hypernet.get_logits(
                        w_g[s:e], li, COMP_MAP[name], inp_norms_group=full_ng[s:e])
                    all_idx.append(logits.argmax(dim=-1))
                idx = torch.cat(all_idx, dim=0)
                mask_g = hypernet.patterns[idx]
                mask = mask_g.view(w.shape)
                proj.weight.data = (w * mask).to(proj.weight.dtype)
                del norms_gpu, full_ng
            layers[li] = layer.cpu()
            torch.cuda.empty_cache()


def _hard_masks_for_layer(hypernet, layer, layer_idx, comp_norms_gpu,
                            chunk_size=50000, dtype=torch.float16,
                            drop_norms=False,
                            wanda_residual_alpha=0.0, target_idx_li=None):
    """Compute the hypernet's full hard 2:4 masks for one layer's 7 linears.
    Returns {name: mask_tensor [out_dim, in_dim]} on GPU in `dtype`.
    If drop_norms=True, the activation norms input to the hypernet is zeroed
    out (matches the FT-time distribution when drop_norms_in_ft is enabled)."""
    masks = {}
    linears = get_llama_linears(layer)
    with torch.no_grad():
        for name, proj in linears.items():
            w = proj.weight.data.float()
            out_dim, in_dim = w.shape
            gpr = in_dim // 4
            w_g = weight_to_groups(w)
            inp_ng = make_grouped_norms(comp_norms_gpu[name], out_dim)
            if drop_norms:
                inp_ng = torch.zeros_like(inp_ng)
            # Wanda residual bias (constant, non-decaying)
            wanda_pb_full = None
            if wanda_residual_alpha > 0 and target_idx_li and name in target_idx_li:
                wanda_idx_full = target_idx_li[name].long().to(w_g.device)
                wanda_pb_full = wanda_residual_alpha * F.one_hot(
                    wanda_idx_full, hypernet.num_patterns).float()

            all_idx = []
            for s in range(0, w_g.shape[0], chunk_size):
                e = min(s + chunk_size, w_g.shape[0])
                ef = _extra_feats(
                    hypernet, w_g[s:e], inp_ng[s:e],
                    torch.arange(s, e, device=w_g.device), gpr, out_dim)
                pb = wanda_pb_full[s:e] if wanda_pb_full is not None else None
                lo = hypernet.get_logits(
                    w_g[s:e], layer_idx, COMP_MAP[name],
                    inp_norms_group=inp_ng[s:e], prior_bias=pb, **ef)
                all_idx.append(lo.argmax(-1))
            idx = torch.cat(all_idx, 0)
            mask = hypernet.patterns[idx].view(w.shape).to(dtype)
            masks[name] = mask
    return masks


def _last_layer_lm_loss_inner(
    layer, layer_idx, hypernet, optimizer_ft,
    inps_li_cpu, calib_token_ids, layer_kwargs, comp_norms_gpu,
    model_norm, model_lm_head,
    inner_steps, rows_per_step, tau, extra_dense_layers=None,
    subsequent_pruned_layers=None, drop_norms_in_ft=False,
    seq_chunks=1):
    """
    Inner FT loop for the LAST pruned layer using a downstream LM CE loss
    instead of local reconstruction.

    For each step:
      1. Generate a HARD mask for all rows of every component (no grad).
      2. Generate a DIFFERENTIABLE soft mask for a random row slice
         (rows_per_step rows) of every component, replacing those rows in
         the hard mask. Only the soft rows carry gradient.
      3. Forward through this layer with the combined mask via output hooks
         on each linear (so the gradient flows from the hook output back
         through the differentiable mask portion to the hypernet).
      4. (Optional) forward through any subsequent dense layers.
      5. Apply final RMSNorm + lm_head → logits.
      6. Cross-entropy loss against shifted token IDs.
      7. Backward + step.

    `extra_dense_layers` (list of (li, module) for dense layers between
    this one and the head) is required when this is layer N-2 and layer
    N-1 is dense (skip_boundary_layers mode).
    """
    linears = get_llama_linears(layer)
    n_comp = len(linears)
    m = 4
    n_samples = inps_li_cpu.shape[0]

    # Move final norm + lm_head to GPU once.
    model_norm.to(DEVICE)
    model_lm_head.to(DEVICE)
    if extra_dense_layers:
        for _, l in extra_dense_layers:
            l.to(DEVICE)
    if subsequent_pruned_layers:
        for _, l, _ in subsequent_pruned_layers:
            l.to(DEVICE)

    losses = []
    for step in range(inner_steps):
        sample_idx = step % n_samples
        inp_sample = inps_li_cpu[sample_idx].unsqueeze(0).to(DEVICE)
        target_ids = calib_token_ids[sample_idx].unsqueeze(0).to(DEVICE)

        optimizer_ft.zero_grad()

        masks = {}
        for name, proj in linears.items():
            comp_idx = COMP_MAP[name]
            w = proj.weight.detach().float()
            out_dim, in_dim = w.shape
            norms = comp_norms_gpu[name]

            # Hard mask for all rows (no grad)
            gpr = in_dim // m
            with torch.no_grad():
                w_g_full = w.contiguous().view(-1, m)
                inp_ng_full = make_grouped_norms(norms, out_dim)
                if drop_norms_in_ft:
                    inp_ng_full = torch.zeros_like(inp_ng_full)
                hard_chunks = []
                for s in range(0, w_g_full.shape[0], 50000):
                    e = min(s + 50000, w_g_full.shape[0])
                    ef = _extra_feats(
                        hypernet, w_g_full[s:e], inp_ng_full[s:e],
                        torch.arange(s, e, device=w_g_full.device), gpr, out_dim)
                    lo = hypernet.get_logits(
                        w_g_full[s:e], layer_idx, comp_idx,
                        inp_norms_group=inp_ng_full[s:e], **ef)
                    hard_chunks.append(lo.argmax(-1))
                hard_idx = torch.cat(hard_chunks, 0)
                hard_mask = hypernet.patterns[hard_idx].view(out_dim, in_dim)

            # Differentiable mask for sampled rows (carries gradient)
            R = min(rows_per_step, out_dim)
            rs = random.randint(0, out_dim - R)
            re_ = rs + R
            w_rows = w[rs:re_]
            w_gc = w_rows.contiguous().view(-1, m)
            inp_ng_R = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
            if drop_norms_in_ft:
                inp_ng_R = torch.zeros_like(inp_ng_R)
            soft_ef = _extra_feats(
                hypernet, w_gc, inp_ng_R,
                torch.arange(rs * gpr, re_ * gpr, device=w_gc.device), gpr, out_dim)
            soft_mask_groups = hypernet.get_mask(
                w_gc, layer_idx, comp_idx, tau=tau,
                inp_norms_group=inp_ng_R, **soft_ef)
            soft_mask = soft_mask_groups.view(R, in_dim)

            # Build full mask via concatenation (preserves grad on soft slice
            # without an in-place assignment).
            parts = []
            if rs > 0:
                parts.append(hard_mask[:rs])
            parts.append(soft_mask)
            if re_ < out_dim:
                parts.append(hard_mask[re_:])
            full_mask = torch.cat(parts, dim=0)
            assert full_mask.shape == (out_dim, in_dim), \
                f"mask shape mismatch for {name}: {full_mask.shape} vs ({out_dim},{in_dim})"
            masks[name] = full_mask

        # Forward through CURRENT layer with masked weights via post-forward hooks.
        # Cast the mask to the weight's dtype (fp16) so we stay in fp16 end-to-end.
        # The differentiable soft portion of the mask is roughly in [0, 1] so
        # fp16 is fine and the gradient through mask_t → hypernet is preserved.
        handles = []
        for name, proj in linears.items():
            mk = masks[name]
            ow = proj.weight.data
            def make_hook(mask_t, w_t):
                def hook(module, args, output):
                    x = args[0]
                    masked_w = w_t * mask_t.to(w_t.dtype)
                    return nn.functional.linear(x, masked_w, module.bias)
                return hook
            handles.append(proj.register_forward_hook(make_hook(mk, ow)))

        # Hooks on subsequent pruned layers (frozen hard masks, no grad).
        # The hard masks are stored in fp16 and the multiplication stays in
        # fp16 — no fp32 intermediate (avoids OOM in the K=4 case).
        subseq_handles = []
        if subsequent_pruned_layers:
            for _, s_layer, s_masks in subsequent_pruned_layers:
                s_linears = get_llama_linears(s_layer)
                for name, proj in s_linears.items():
                    mk = s_masks[name]               # fp16, detached
                    ow = proj.weight.data            # fp16
                    def make_detached_hook(mask_t, w_t):
                        def hook(module, args, output):
                            x = args[0]
                            masked_w = w_t * mask_t.to(w_t.dtype)
                            return nn.functional.linear(x, masked_w, module.bias)
                        return hook
                    subseq_handles.append(
                        proj.register_forward_hook(make_detached_hook(mk, ow)))

        try:
            # transformers v5+ LlamaDecoderLayer.forward returns a tensor,
            # NOT a tuple — so DO NOT index [0] (that would drop the batch dim).
            hidden = layer(inp_sample,
                            **kwargs_to_device(layer_kwargs, DEVICE))
            # Forward through any subsequent PRUNED layers (hard mask via hooks).
            # The hook keeps everything in fp16 so no fp32 intermediates are
            # retained in the autograd graph (that was the pre-fix OOM cause).
            if subsequent_pruned_layers:
                for _, s_layer, _ in subsequent_pruned_layers:
                    hidden = s_layer(hidden,
                                **kwargs_to_device(layer_kwargs, DEVICE))
            # Forward through any extra DENSE layers (legacy / variant E)
            if extra_dense_layers:
                for _, l in extra_dense_layers:
                    hidden = l(hidden,
                                **kwargs_to_device(layer_kwargs, DEVICE))
        finally:
            for h in handles:
                h.remove()
            for h in subseq_handles:
                h.remove()

        # Shift once, then optionally chunk along seq dim to cap the
        # peak memory of norm + lm_head + CE. Each chunk runs its own
        # backward with retain_graph=True so the shared upstream graph
        # (layer + subsequent + hooks) persists until the final chunk.
        hidden_pred = hidden[:, :-1, :]
        shift_labels = target_ids[..., 1:].contiguous()
        seq_len_m1 = hidden_pred.shape[1]

        if seq_chunks > 1 and seq_len_m1 >= seq_chunks:
            h_chunks = hidden_pred.chunk(seq_chunks, dim=1)
            l_chunks = shift_labels.chunk(seq_chunks, dim=1)
            total_loss_val = 0.0
            n_last = len(h_chunks) - 1
            for ci, (hc, lc) in enumerate(zip(h_chunks, l_chunks)):
                hn = model_norm(hc)
                lo = model_lm_head(hn)
                ce = nn.functional.cross_entropy(
                    lo.reshape(-1, lo.shape[-1]),
                    lc.reshape(-1),
                    reduction="sum") / float(seq_len_m1)
                ce.backward(retain_graph=(ci < n_last))
                total_loss_val += ce.item()
                del hn, lo, ce
            loss_scalar = total_loss_val
            del h_chunks, l_chunks
        else:
            hn = model_norm(hidden_pred)
            logits = model_lm_head(hn)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                shift_labels.reshape(-1))
            loss.backward()
            loss_scalar = loss.item()
            del hn, logits, loss

        optimizer_ft.step()
        losses.append(loss_scalar)
        del masks, hidden, hidden_pred, shift_labels

    # Move large modules back to CPU
    model_norm.cpu()
    model_lm_head.cpu()
    if extra_dense_layers:
        for _, l in extra_dense_layers:
            l.cpu()
    torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses))


def _build_soft_hard_mask_for_layer(
    layer, layer_idx, hypernet, comp_norms_gpu, rows_per_step, tau,
    drop_norms=False, m=4):
    """
    For one layer, build {name: full_mask} where each mask is:
      - hard mask (no grad, argmax) for non-sampled rows
      - soft mask (Gumbel-softmax, grad through hypernet) for a random
        R=rows_per_step row slice
    Returns the dict and also returns a list of linears for convenience.
    """
    linears = get_llama_linears(layer)
    masks = {}
    for name, proj in linears.items():
        comp_idx = COMP_MAP[name]
        w = proj.weight.detach().float()
        out_dim, in_dim = w.shape
        norms = comp_norms_gpu[name]

        with torch.no_grad():
            w_g_full = w.contiguous().view(-1, m)
            inp_ng_full = make_grouped_norms(norms, out_dim)
            if drop_norms:
                inp_ng_full = torch.zeros_like(inp_ng_full)
            hard_chunks = []
            for s in range(0, w_g_full.shape[0], 50000):
                e = min(s + 50000, w_g_full.shape[0])
                lo = hypernet.get_logits(
                    w_g_full[s:e], layer_idx, comp_idx,
                    inp_norms_group=inp_ng_full[s:e])
                hard_chunks.append(lo.argmax(-1))
            hard_idx = torch.cat(hard_chunks, 0)
            hard_mask = hypernet.patterns[hard_idx].view(out_dim, in_dim)

        R = min(rows_per_step, out_dim)
        rs = random.randint(0, out_dim - R)
        re_ = rs + R
        w_rows = w[rs:re_]
        w_gc = w_rows.contiguous().view(-1, m)
        inp_ng_R = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
        if drop_norms:
            inp_ng_R = torch.zeros_like(inp_ng_R)
        soft_mask_groups = hypernet.get_mask(
            w_gc, layer_idx, comp_idx, tau=tau,
            inp_norms_group=inp_ng_R)
        soft_mask = soft_mask_groups.view(R, in_dim)

        parts = []
        if rs > 0: parts.append(hard_mask[:rs])
        parts.append(soft_mask)
        if re_ < out_dim: parts.append(hard_mask[re_:])
        masks[name] = torch.cat(parts, dim=0)
    return masks, linears


def _block_recon_inner(
    layers, li_indices, hypernet, optimizer_ft,
    inps_li_cpu, layer_kwargs, block_comp_norms_gpu,
    inner_steps, rows_per_step, tau, drop_norms_in_ft=False):
    """
    Block-level reconstruction FT for a 2+ layer block.
    Objective: MSE( block_masked_output, block_dense_output ).
    Both layers' masks are differentiable simultaneously.
    """
    ft_nsamples = inps_li_cpu.shape[0]
    block_layer_modules = [layers[li] for li in li_indices]

    # Precompute dense block output per sample (using ORIGINAL weights, no hooks)
    dense_block_outputs = []
    for j in range(ft_nsamples):
        with torch.no_grad():
            h = inps_li_cpu[j].unsqueeze(0).to(DEVICE)
            for lyr in block_layer_modules:
                h = lyr(h, **kwargs_to_device(layer_kwargs, DEVICE))
            dense_block_outputs.append(h.detach().to(torch.float16))

    losses = []
    for step in range(inner_steps):
        sample_idx = step % ft_nsamples
        inp_sample = inps_li_cpu[sample_idx].unsqueeze(0).to(DEVICE)
        dense_target = dense_block_outputs[sample_idx].float()

        optimizer_ft.zero_grad()

        # Build differentiable masks for every layer in the block
        all_masks = {}  # (li, comp_name) → full_mask
        for li in li_indices:
            masks, _ = _build_soft_hard_mask_for_layer(
                layers[li], li, hypernet, block_comp_norms_gpu[li],
                rows_per_step, tau, drop_norms=drop_norms_in_ft)
            for name, mk in masks.items():
                all_masks[(li, name)] = mk

        # Register hooks on every linear in every block layer
        handles = []
        for li in li_indices:
            linears = get_llama_linears(layers[li])
            for name, proj in linears.items():
                mk = all_masks[(li, name)]
                ow = proj.weight.data
                def make_hook(mask_t, w_t):
                    def hook(module, args, output):
                        x = args[0]
                        masked_w = w_t * mask_t.to(w_t.dtype)
                        return nn.functional.linear(x, masked_w, module.bias)
                    return hook
                handles.append(proj.register_forward_hook(make_hook(mk, ow)))

        try:
            h = inp_sample
            for lyr in block_layer_modules:
                h = lyr(h, **kwargs_to_device(layer_kwargs, DEVICE))
            block_masked_out = h.float()
            loss = nn.functional.mse_loss(block_masked_out, dense_target)
            loss.backward()
            optimizer_ft.step()
            losses.append(loss.item())
        finally:
            for hh in handles:
                hh.remove()
        del all_masks, h

    del dense_block_outputs
    gc.collect(); torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses))


def _block_lm_loss_inner(
    layers, li_indices, hypernet, optimizer_ft,
    inps_li_cpu, calib_token_ids, layer_kwargs, block_comp_norms_gpu,
    model_norm, model_lm_head, inner_steps, rows_per_step, tau,
    drop_norms_in_ft=False):
    """
    Block-level LM-loss FT for the final block. Both layers differentiable.
    Forward: block_input → layer_0(masked) → layer_1(masked) → norm → lm_head → CE.
    """
    ft_nsamples = inps_li_cpu.shape[0]
    block_layer_modules = [layers[li] for li in li_indices]

    model_norm.to(DEVICE)
    model_lm_head.to(DEVICE)

    losses = []
    for step in range(inner_steps):
        sample_idx = step % ft_nsamples
        inp_sample = inps_li_cpu[sample_idx].unsqueeze(0).to(DEVICE)
        target_ids = calib_token_ids[sample_idx].unsqueeze(0).to(DEVICE)

        optimizer_ft.zero_grad()

        all_masks = {}
        for li in li_indices:
            masks, _ = _build_soft_hard_mask_for_layer(
                layers[li], li, hypernet, block_comp_norms_gpu[li],
                rows_per_step, tau, drop_norms=drop_norms_in_ft)
            for name, mk in masks.items():
                all_masks[(li, name)] = mk

        handles = []
        for li in li_indices:
            linears = get_llama_linears(layers[li])
            for name, proj in linears.items():
                mk = all_masks[(li, name)]
                ow = proj.weight.data
                def make_hook(mask_t, w_t):
                    def hook(module, args, output):
                        x = args[0]
                        masked_w = w_t * mask_t.to(w_t.dtype)
                        return nn.functional.linear(x, masked_w, module.bias)
                    return hook
                handles.append(proj.register_forward_hook(make_hook(mk, ow)))

        try:
            h = inp_sample
            for lyr in block_layer_modules:
                h = lyr(h, **kwargs_to_device(layer_kwargs, DEVICE))
            h = model_norm(h)
            logits = model_lm_head(h)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1))
            loss.backward()
            optimizer_ft.step()
            losses.append(loss.item())
        finally:
            for hh in handles:
                hh.remove()
        del all_masks, h, logits, shift_logits, shift_labels

    model_norm.cpu()
    model_lm_head.cpu()
    torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses))


def cascade_ft_perlayer(
    layers, num_layers, hypernet_template,
    inps_cascade, layer_kwargs, ncalib, ft_nsamples,
    comp_norms_all, target_idx_all,
    cascade_inner_steps, rows_per_step, tau, t0,
    per_layer_sup_steps=200, sup_lr=1e-3, ft_lr=3e-4,
    last_layer_lm_loss=False, last_layer_lm_inner_steps=200,
    lm_loss_last_k_layers=1,
    calib_token_ids=None, model_norm=None, model_lm_head=None,
    pretrained_state=None,
    drop_norms_in_ft=False, wanda_residual_alpha=0.0):
    """
    Per-layer-hypernet cascade FT. Each layer gets its OWN hypernet
    (warm-initialized from the previous layer's trained state). This
    eliminates the shared-function interference that plagued the shared
    variant.

    Flow per layer li:
      1. Warm-init hypernet from layer li-1 (or random for li=0).
      2. Fresh optimizer.
      3. Per-layer supervised Wanda-imitation (~200 steps, 7 components).
      4. Per-layer cascade FT (recon or LM-loss for last K layers).
      5. Apply hard V5 mask, propagate cascade.
      6. Save hypernet state for next layer's warm init.
    """
    v5_recon_per_layer = []
    prior_recon_per_layer = []
    agree_per_layer = []

    inps = inps_cascade
    outs = torch.zeros_like(inps)

    # Determine LM-loss layer set
    last_pruned_idx = num_layers - 1
    if last_layer_lm_loss and lm_loss_last_k_layers > 0:
        all_pruned = list(range(num_layers))
        lm_loss_layer_set = set(all_pruned[-lm_loss_last_k_layers:])
    else:
        lm_loss_layer_set = set()

    # Hypernet warm-init state (None = random init for layer 0)
    prev_state = None
    BATCH_GROUPS = 50_000
    m = 4

    for li in range(num_layers):
        layer = layers[li].to(DEVICE)
        linears = get_llama_linears(layer)

        # ---- (1) Initialize hypernet for this layer ----
        hypernet = copy.deepcopy(hypernet_template).to(DEVICE).float()
        if pretrained_state is not None:
            # Best mode: start from globally-supervised state for every layer.
            # Each layer's FT is independent — no inter-layer interference.
            hypernet.load_state_dict(pretrained_state)
        elif prev_state is not None:
            hypernet.load_state_dict(prev_state)  # warm init from prev layer
        else:
            hypernet._init_weights()  # random for layer 0

        # ---- (2) Fresh optimizer ----
        optimizer = torch.optim.AdamW(hypernet.parameters(), lr=ft_lr, weight_decay=0.01)

        # ---- (3) Per-layer supervised pretraining ----
        # Skipped when per_layer_sup_steps==0 (used by the recon-only variant).
        if per_layer_sup_steps > 0 and target_idx_all[li]:  # skip if boundary
            sup_opt = torch.optim.AdamW(hypernet.parameters(), lr=sup_lr, weight_decay=0.01)
            sup_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                sup_opt, T_max=per_layer_sup_steps)
            comp_names = list(target_idx_all[li].keys())
            for step in range(per_layer_sup_steps):
                name = random.choice(comp_names)
                ci = COMP_MAP[name]
                proj = linears[name]
                w = proj.weight.data.float()
                out_dim, in_dim = w.shape
                gpr = in_dim // m
                w_g = weight_to_groups(w)
                N = w_g.shape[0]
                tgt = target_idx_all[li][name].long().to(DEVICE)
                norms = comp_norms_all[li][name].to(DEVICE)
                inp_ng = make_grouped_norms(norms, out_dim)

                batch = min(BATCH_GROUPS, N)
                idx = torch.randint(0, N, (batch,), device=DEVICE)
                ef = _extra_feats(hypernet, w_g[idx], inp_ng[idx],
                                   idx.float(), gpr, out_dim)
                sup_opt.zero_grad()
                logits = hypernet.get_logits(
                    w_g[idx], li, ci, inp_norms_group=inp_ng[idx], **ef)
                loss = F.cross_entropy(logits, tgt[idx])
                loss.backward()
                sup_opt.step()
                sup_sched.step()
            del sup_opt, sup_sched
            # Reset FT optimizer (supervised changed the params)
            optimizer = torch.optim.AdamW(
                hypernet.parameters(), lr=ft_lr, weight_decay=0.01)

        # ---- (4) Wanda baseline recon for this layer ----
        wm, _, _, _ = compute_wanda_masks(layer, inps, ncalib, layer_kwargs, DEVICE)
        wanda_recon = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                comp_inputs, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = comp_inputs.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * wm[name]).to(x.dtype), proj.bias)
                    wanda_recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        wanda_recon /= ft_nsamples
        prior_recon_per_layer.append(wanda_recon)

        # ---- (5) Per-layer cascade FT ----
        comp_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[li].items()}
        is_lm = li in lm_loss_layer_set

        if is_lm and calib_token_ids is not None and model_norm is not None:
            # LM-loss FT (same as shared version but per-layer hypernet)
            subseq_indices = sorted(j for j in lm_loss_layer_set if j > li)
            subsequent_pruned = []
            for j in subseq_indices:
                if next(layers[j].parameters()).device != DEVICE:
                    layers[j] = layers[j].to(DEVICE)
                s_norms = {n: v.to(DEVICE) for n, v in comp_norms_all[j].items()}
                # For subsequent layers' hard masks, use the CURRENT hypernet
                # (which has been warm-inited from prev layer but not yet
                # FT'd for layer j). This is the best available approx.
                s_masks = _hard_masks_for_layer(
                    hypernet, layers[j], j, s_norms, dtype=torch.float16)
                subsequent_pruned.append((j, layers[j], s_masks))
                del s_norms
            lm_rows = max(50, rows_per_step // max(1, 1 + len(subsequent_pruned)))
            lm_ft_nsamples = min(4, ft_nsamples)
            avg_loss = _last_layer_lm_loss_inner(
                layer, li, hypernet, optimizer,
                inps[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
                comp_norms_gpu, model_norm, model_lm_head,
                last_layer_lm_inner_steps, lm_rows, tau,
                subsequent_pruned_layers=subsequent_pruned if subsequent_pruned else None)
            for _, _, sm in subsequent_pruned:
                del sm
            del subsequent_pruned
        else:
            # Standard recon FT (reuses layer_visit_ft)
            avg_loss = layer_visit_ft(
                hypernet, optimizer, layer, li, linears,
                inps[:ft_nsamples], layer_kwargs, comp_norms_gpu,
                ft_nsamples, cascade_inner_steps, rows_per_step,
                tau, num_layers,
                drop_norms_in_ft=drop_norms_in_ft,
                wanda_residual_alpha=wanda_residual_alpha,
                target_idx_li=target_idx_all[li] if target_idx_all else None)

        # ---- (6) Hard masks + V5 recon eval ----
        pred_masks = {}
        agree_total, agree_count = 0, 0
        with torch.no_grad():
            patterns_gpu = hypernet.patterns
            for name, proj in linears.items():
                w = proj.weight.data.float()
                out_dim_e, in_dim_e = w.shape
                gpr_e = in_dim_e // m
                w_g = weight_to_groups(w)
                inp_ng = make_grouped_norms(comp_norms_gpu[name], out_dim_e)
                if drop_norms_in_ft:
                    inp_ng = torch.zeros_like(inp_ng)
                # Wanda residual bias for hard-mask eval
                wanda_pb = None
                if (wanda_residual_alpha > 0 and target_idx_all
                        and name in target_idx_all[li]):
                    wi = target_idx_all[li][name].long().to(w_g.device)
                    wanda_pb = wanda_residual_alpha * F.one_hot(wi, 6).float()
                all_idx = []
                for s in range(0, w_g.shape[0], 50000):
                    e = min(s + 50000, w_g.shape[0])
                    ef = _extra_feats(
                        hypernet, w_g[s:e], inp_ng[s:e],
                        torch.arange(s, e, device=w_g.device), gpr_e, out_dim_e)
                    pb = wanda_pb[s:e] if wanda_pb is not None else None
                    lo = hypernet.get_logits(
                        w_g[s:e], li, COMP_MAP[name],
                        inp_norms_group=inp_ng[s:e], prior_bias=pb, **ef)
                    all_idx.append(lo.argmax(-1))
                idx = torch.cat(all_idx, 0)
                mask = patterns_gpu[idx].view(w.shape)
                pred_masks[name] = mask
                wanda_idx = wanda_mask_to_pattern_idx(
                    wm[name].view(-1, 4), patterns_gpu)
                agree_total += (idx == wanda_idx).sum().item()
                agree_count += idx.numel()

        v5_recon = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                comp_inputs, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = comp_inputs.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * pred_masks[name]).to(x.dtype), proj.bias)
                    v5_recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        v5_recon /= ft_nsamples
        v5_recon_per_layer.append(v5_recon)
        agree_per_layer.append(agree_total / agree_count)

        # ---- (7) Apply hard mask + propagate ----
        with torch.no_grad():
            for name, proj in linears.items():
                w = proj.weight.data.float()
                proj.weight.data = (w * pred_masks[name]).to(proj.weight.dtype)
        for j in range(ncalib):
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0).to(DEVICE),
                    **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
        inps, outs = outs, inps

        # ---- (8) Save state for next layer's warm init, cleanup ----
        prev_state = copy.deepcopy(hypernet.state_dict())
        layers[li] = layer.cpu()
        del hypernet, optimizer, pred_masks, comp_norms_gpu, wm, layer, linears
        gc.collect(); torch.cuda.empty_cache()

        if li % 2 == 0 or li == num_layers - 1:
            delta = (v5_recon - wanda_recon) / max(wanda_recon, 1e-12) * 100
            tag = "LM" if is_lm else "recon"
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: perlayer-{tag}  "
                  f"wanda={wanda_recon:.6f}  v5={v5_recon:.6f}  "
                  f"Δ={delta:+.1f}%  agree={agree_total/agree_count:.4f}")

    return v5_recon_per_layer, prior_recon_per_layer, agree_per_layer


def _lm_loss_inner_sequential(
    layer, layer_idx, hypernet, optimizer,
    inps_li_cpu, calib_token_ids, layer_kwargs, comp_norms_gpu,
    model_norm, model_lm_head,
    inner_steps, rows_per_step, tau,
    subsequent_pruned_layers=None,
    wanda_residual_alpha=0.0, target_idx_li=None,
    accumulate_grad=True):
    """
    Memory-efficient LM-loss inner: processes ONE component at a time.

    For each step, iterates over 7 components. For each component:
      - Builds a differentiable mask for THAT component (soft, with grad)
      - Uses precomputed hard masks for the other 6 (no grad)
      - Registers hooks on all 7 linears
      - Forwards through layer → subsequent layers → norm → lm_head → CE
      - Backward (only 1 component's hypernet activations stored)
      - If accumulate_grad=True (Option 3): accumulates, steps after all 7
      - If accumulate_grad=False (Option 2): steps after each component

    Peak GPU: ~6-8 GB (vs 30 GB for the standard all-at-once approach).
    Time: ~7× slower per step (7 full-layer forwards instead of 1).
    """
    linears = get_llama_linears(layer)
    comp_names = list(linears.keys())
    n_comp = len(comp_names)
    m = 4
    n_samples = inps_li_cpu.shape[0]

    model_norm.to(DEVICE)
    model_lm_head.to(DEVICE)
    if subsequent_pruned_layers:
        for _, l, _ in subsequent_pruned_layers:
            l.to(DEVICE)

    # Precompute kwargs once
    kwargs_gpu = kwargs_to_device(layer_kwargs, DEVICE)

    losses = []
    for step in range(inner_steps):
        sample_idx = step % n_samples
        inp_sample = inps_li_cpu[sample_idx].unsqueeze(0).to(DEVICE)
        target_ids = calib_token_ids[sample_idx].unsqueeze(0).to(DEVICE)

        if accumulate_grad:
            optimizer.zero_grad()

        # Precompute hard masks for ALL 7 components (no grad)
        all_hard_masks = {}
        with torch.no_grad():
            for name, proj in linears.items():
                w = proj.weight.data.float()
                out_dim, in_dim = w.shape
                gpr = in_dim // m
                norms = comp_norms_gpu[name]
                w_g = weight_to_groups(w)
                inp_ng = make_grouped_norms(norms, out_dim)
                pb = None
                if wanda_residual_alpha > 0 and target_idx_li and name in target_idx_li:
                    wi = target_idx_li[name].long().to(DEVICE)
                    pb = wanda_residual_alpha * F.one_hot(wi, 6).float()
                chunks = []
                for s in range(0, w_g.shape[0], 50000):
                    e = min(s + 50000, w_g.shape[0])
                    ef = _extra_feats(hypernet, w_g[s:e], inp_ng[s:e],
                                       torch.arange(s, e, device=DEVICE), gpr, out_dim)
                    lo = hypernet.get_logits(
                        w_g[s:e], layer_idx, COMP_MAP[name],
                        inp_norms_group=inp_ng[s:e],
                        prior_bias=pb[s:e] if pb is not None else None, **ef)
                    chunks.append(lo.argmax(-1))
                idx = torch.cat(chunks, 0)
                all_hard_masks[name] = hypernet.patterns[idx].view(w.shape).to(torch.float16)

        # Process each component: 1 differentiable + 6 hard
        step_loss = 0.0
        for active_name in comp_names:
            torch.cuda.empty_cache()  # free cached blocks from previous component
            if not accumulate_grad:
                optimizer.zero_grad()

            # Build soft mask for the active component
            proj = linears[active_name]
            ci = COMP_MAP[active_name]
            w = proj.weight.detach().float()
            out_dim, in_dim = w.shape
            gpr = in_dim // m
            norms = comp_norms_gpu[active_name]

            R = min(rows_per_step, out_dim)
            rs = random.randint(0, out_dim - R)
            re_ = rs + R
            w_gc = w[rs:re_].contiguous().view(-1, m)
            inp_ng_R = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
            ef = _extra_feats(hypernet, w_gc, inp_ng_R,
                               torch.arange(rs * gpr, re_ * gpr, device=DEVICE),
                               gpr, out_dim)
            pb_soft = None
            if wanda_residual_alpha > 0 and target_idx_li and active_name in target_idx_li:
                wi = target_idx_li[active_name][rs*gpr:re_*gpr].long().to(DEVICE)
                pb_soft = wanda_residual_alpha * F.one_hot(wi, 6).float()
            soft_mask = hypernet.get_mask(
                w_gc, layer_idx, ci, tau=tau,
                inp_norms_group=inp_ng_R, prior_bias=pb_soft, **ef).view(R, in_dim)

            # Combine: hard mask everywhere except soft region for active comp
            hard_active = all_hard_masks[active_name].float()
            parts = []
            if rs > 0: parts.append(hard_active[:rs])
            parts.append(soft_mask)
            if re_ < out_dim: parts.append(hard_active[re_:])
            active_mask = torch.cat(parts, dim=0)

            # Register hooks: active comp gets differentiable, others get hard
            handles = []
            for name, proj_h in linears.items():
                if name == active_name:
                    mk = active_mask
                else:
                    mk = all_hard_masks[name]
                ow = proj_h.weight.data
                def make_hook(mask_t, w_t):
                    def hook(module, args, output):
                        return nn.functional.linear(args[0], w_t * mask_t.to(w_t.dtype), module.bias)
                    return hook
                handles.append(proj_h.register_forward_hook(make_hook(mk, ow)))

            try:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    hidden = layer(inp_sample, **kwargs_gpu)
                    if subsequent_pruned_layers:
                        for _, s_layer, s_masks in subsequent_pruned_layers:
                            s_handles = []
                            s_linears = get_llama_linears(s_layer)
                            for sn, sp in s_linears.items():
                                smk = s_masks[sn]
                                sow = sp.weight.data
                                def make_sh(m_t, w_t):
                                    def h(mod, args, out):
                                        return nn.functional.linear(args[0], w_t * m_t.to(w_t.dtype), mod.bias)
                                    return h
                                s_handles.append(sp.register_forward_hook(make_sh(smk, sow)))
                            hidden = s_layer(hidden, **kwargs_gpu)
                            for sh in s_handles:
                                sh.remove()
                    hidden = model_norm(hidden)
                    logits = model_lm_head(hidden)
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = target_ids[..., 1:].contiguous()
                loss = nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.view(-1)) / n_comp
                loss.backward()
                step_loss += loss.item()
            finally:
                for h in handles:
                    h.remove()

            if not accumulate_grad:
                optimizer.step()

            del active_mask, soft_mask, hidden, logits

        if accumulate_grad:
            optimizer.step()
        losses.append(step_loss)

    model_norm.cpu()
    model_lm_head.cpu()
    if subsequent_pruned_layers:
        pass  # caller manages subsequent layer lifecycle
    torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses))


def _e2e_lm_loss_inner(
    layer, layer_idx, hypernet, optimizer,
    inps_li_cpu, calib_token_ids, layer_kwargs, comp_norms_gpu,
    model_norm, model_lm_head,
    subsequent_layers_info,  # [(li, layer_module)] for layers li+1...31
    subsequent_hard_masks,   # [{name: mask_fp16}] one per subsequent layer
    inner_steps, rows_per_step, tau,
    wanda_residual_alpha=0.0, target_idx_li=None):
    """
    End-to-end LM-loss with GRADIENT CHECKPOINTING on subsequent layers.

    Uses temporary in-place weight replacement (not hooks) for subsequent
    layers, which is compatible with torch.utils.checkpoint. The current
    layer uses hooks for differentiable mask (same as _last_layer_lm_loss_inner).

    All subsequent layers must be on GPU before calling this function.
    """
    linears = get_llama_linears(layer)
    n_comp = len(linears)
    m = 4
    n_samples = inps_li_cpu.shape[0]

    model_norm.to(DEVICE)
    model_lm_head.to(DEVICE)
    kwargs_gpu = kwargs_to_device(layer_kwargs, DEVICE)

    losses = []
    for step in range(inner_steps):
        sample_idx = step % n_samples
        inp_sample = inps_li_cpu[sample_idx].unsqueeze(0).to(DEVICE)
        target_ids = calib_token_ids[sample_idx].unsqueeze(0).to(DEVICE)

        optimizer.zero_grad()

        # Build differentiable masks for current layer (hard + soft blend)
        masks = {}
        for name, proj in linears.items():
            comp_idx = COMP_MAP[name]
            w = proj.weight.detach().float()
            out_dim, in_dim = w.shape
            gpr = in_dim // m
            norms = comp_norms_gpu[name]

            with torch.no_grad():
                w_g_full = w.contiguous().view(-1, m)
                inp_ng_full = make_grouped_norms(norms, out_dim)
                hard_chunks = []
                for s in range(0, w_g_full.shape[0], 50000):
                    e_ = min(s + 50000, w_g_full.shape[0])
                    ef = _extra_feats(hypernet, w_g_full[s:e_], inp_ng_full[s:e_],
                                       torch.arange(s, e_, device=DEVICE), gpr, out_dim)
                    pb = None
                    if wanda_residual_alpha > 0 and target_idx_li and name in target_idx_li:
                        wi = target_idx_li[name][s:e_].long().to(DEVICE)
                        pb = wanda_residual_alpha * F.one_hot(wi, 6).float()
                    lo = hypernet.get_logits(w_g_full[s:e_], layer_idx, comp_idx,
                                              inp_norms_group=inp_ng_full[s:e_], prior_bias=pb, **ef)
                    hard_chunks.append(lo.argmax(-1))
                hard_mask = hypernet.patterns[torch.cat(hard_chunks, 0)].view(out_dim, in_dim)

            R = min(rows_per_step, out_dim)
            rs = random.randint(0, out_dim - R)
            re_ = rs + R
            w_gc = w[rs:re_].contiguous().view(-1, m)
            inp_ng_R = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
            ef = _extra_feats(hypernet, w_gc, inp_ng_R,
                               torch.arange(rs * gpr, re_ * gpr, device=DEVICE), gpr, out_dim)
            pb_soft = None
            if wanda_residual_alpha > 0 and target_idx_li and name in target_idx_li:
                wi = target_idx_li[name][rs*gpr:re_*gpr].long().to(DEVICE)
                pb_soft = wanda_residual_alpha * F.one_hot(wi, 6).float()
            soft_mask = hypernet.get_mask(
                w_gc, layer_idx, comp_idx, tau=tau,
                inp_norms_group=inp_ng_R, prior_bias=pb_soft, **ef).view(R, in_dim)

            parts = []
            if rs > 0: parts.append(hard_mask[:rs])
            parts.append(soft_mask)
            if re_ < out_dim: parts.append(hard_mask[re_:])
            masks[name] = torch.cat(parts, dim=0)

        # Forward through current layer with hooks (differentiable mask)
        handles = []
        for name, proj in linears.items():
            mk, ow = masks[name], proj.weight.data
            def make_hook(mask_t, w_t):
                def hook(module, args, output):
                    return nn.functional.linear(args[0], w_t * mask_t.to(w_t.dtype), module.bias)
                return hook
            handles.append(proj.register_forward_hook(make_hook(mk, ow)))

        try:
            hidden = layer(inp_sample, **kwargs_gpu)
        finally:
            for h in handles:
                h.remove()

        # Forward through subsequent layers with CHECKPOINTED weight replacement
        for (sli, sl), smasks in zip(subsequent_layers_info, subsequent_hard_masks):
            def make_ckpt_fn(layer_mod, masks_dict, kw):
                def fn(h):
                    saved = {}
                    with torch.no_grad():
                        for nm, pr in get_llama_linears(layer_mod).items():
                            saved[nm] = pr.weight.data.clone()
                            pr.weight.data = (pr.weight.data * masks_dict[nm]).to(pr.weight.dtype)
                    out = layer_mod(h, **kw)
                    with torch.no_grad():
                        for nm, pr in get_llama_linears(layer_mod).items():
                            pr.weight.data = saved[nm]
                    return out
                return fn
            hidden = grad_checkpoint(make_ckpt_fn(sl, smasks, kwargs_gpu),
                                      hidden, use_reentrant=False)

        hidden = model_norm(hidden)
        logits = model_lm_head(hidden)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = target_ids[..., 1:].contiguous()
        loss = nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        del masks, hidden, logits

    model_norm.cpu()
    model_lm_head.cpu()
    torch.cuda.empty_cache()
    return sum(losses) / max(1, len(losses))


def cascade_ft_percomp(
    layers, num_layers, hypernet_template,
    inps_cascade, layer_kwargs, ncalib, ft_nsamples,
    comp_norms_all, target_idx_all,
    cascade_inner_steps, tau, t0,
    sup_lr=1e-3, ft_lr=3e-4,
    pretrained_state=None,
    per_comp_sup_steps=50,
    gpu_backward_budget_gb=10.0,
    wanda_residual_alpha=0.0,
    last_layer_lm_loss=False,
    last_layer_lm_inner_steps=200,
    lm_loss_last_k_layers=1,
    lm_from_layer=-1,  # if >= 0: use end-to-end LM loss for layers >= this
    calib_token_ids=None, model_norm=None, model_lm_head=None):
    """
    Per-COMPONENT hypernet cascade FT. Each of the 7 linear projections in
    each layer gets its own hypernet copy (forked from global supervised
    state), fine-tuned with per-component recon loss.

    For the last K layers (if last_layer_lm_loss=True) or layers >= lm_from_layer:
    use shared-hypernet end-to-end LM-loss instead of per-component recon.
    lm_from_layer uses checkpoint-based end-to-end LM (efficient, full rows).
    last_layer_lm_loss uses the existing hook-based approach (for K=1-2).
    """
    v5_recon_per_layer = []
    prior_recon_per_layer = []
    agree_per_layer = []

    inps = inps_cascade
    outs = torch.zeros_like(inps)
    m = 4

    # LM-loss layer set (for the hybrid: per-component recon + shared LM-loss)
    if last_layer_lm_loss and lm_loss_last_k_layers > 0:
        all_pruned = list(range(num_layers))
        lm_loss_layer_set = set(all_pruned[-lm_loss_last_k_layers:])
    else:
        lm_loss_layer_set = set()

    for li in range(num_layers):
        layer = layers[li].to(DEVICE)
        linears = get_llama_linears(layer)

        # Wanda baseline recon
        wm, _, _, _ = compute_wanda_masks(layer, inps, ncalib, layer_kwargs, DEVICE)
        wanda_recon = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                ci_dict, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = ci_dict.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * wm[name]).to(x.dtype), proj.bias)
                    wanda_recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        wanda_recon /= ft_nsamples
        prior_recon_per_layer.append(wanda_recon)

        is_lm = li in lm_loss_layer_set
        is_e2e = (lm_from_layer >= 0 and li >= lm_from_layer
                  and calib_token_ids is not None and model_norm is not None)
        comp_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[li].items()}

        # ---- End-to-end LM layers (hybrid): checkpoint-based forward ----
        if is_e2e and not is_lm:
            shared_hyp = copy.deepcopy(hypernet_template).to(DEVICE).float()
            if pretrained_state is not None:
                shared_hyp.load_state_dict(pretrained_state)
            e2e_opt = torch.optim.AdamW(shared_hyp.parameters(), lr=ft_lr, weight_decay=0.01)

            # Load all subsequent layers to GPU + compute their hard masks
            subseq_info = []
            subseq_masks = []
            for j in range(li + 1, num_layers):
                if next(layers[j].parameters()).device != DEVICE:
                    layers[j] = layers[j].to(DEVICE)
                s_norms = {n: v.to(DEVICE) for n, v in comp_norms_all[j].items()}
                smask = _hard_masks_for_layer(
                    shared_hyp, layers[j], j, s_norms, dtype=torch.float16,
                    wanda_residual_alpha=wanda_residual_alpha,
                    target_idx_li=target_idx_all[j])
                subseq_info.append((j, layers[j]))
                subseq_masks.append(smask)
                del s_norms

            torch.cuda.reset_peak_memory_stats()
            avg_lm = _e2e_lm_loss_inner(
                layer, li, shared_hyp, e2e_opt,
                inps[:min(4, ft_nsamples)], calib_token_ids, layer_kwargs,
                comp_norms_gpu, model_norm, model_lm_head,
                subseq_info, subseq_masks,
                last_layer_lm_inner_steps, 400, tau,  # rows=400 (full, checkpoint saves memory)
                wanda_residual_alpha=wanda_residual_alpha,
                target_idx_li=target_idx_all[li])
            peak_mem = torch.cuda.max_memory_allocated() / 1e9

            # Apply hard masks from the shared hypernet
            pred_masks = _hard_masks_for_layer(
                shared_hyp, layer, li, comp_norms_gpu, dtype=torch.float32,
                wanda_residual_alpha=wanda_residual_alpha,
                target_idx_li=target_idx_all[li])
            agree_total_layer, agree_count_layer = 0, 0
            for name, proj in linears.items():
                wi = wanda_mask_to_pattern_idx(wm[name].view(-1, m), shared_hyp.patterns)
                vi = wanda_mask_to_pattern_idx(pred_masks[name].view(-1, m), shared_hyp.patterns)
                agree_total_layer += (vi == wi).sum().item()
                agree_count_layer += vi.numel()
            v5_recon_total = 0.0
            with torch.no_grad():
                for j in range(ft_nsamples):
                    ci_d, _ = collect_component_inputs(
                        layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                    for name, proj in linears.items():
                        w = proj.weight.detach().float()
                        x = ci_d.pop(name).float()
                        dense = nn.functional.linear(x, w, proj.bias)
                        pruned = nn.functional.linear(
                            x, (w * pred_masks[name]).to(x.dtype), proj.bias)
                        v5_recon_total += nn.functional.mse_loss(pruned, dense).item() / len(linears)
            v5_recon_total /= ft_nsamples
            with torch.no_grad():
                for name, proj in linears.items():
                    w = proj.weight.data.float()
                    proj.weight.data = (w * pred_masks[name]).to(proj.weight.dtype)

            # Unload subsequent layers
            for j in range(li + 1, num_layers):
                layers[j] = layers[j].cpu()
            del shared_hyp, e2e_opt, pred_masks, subseq_info, subseq_masks
            gc.collect(); torch.cuda.empty_cache()
            max_rows_log = {"q": f"e2e({peak_mem:.0f}GB)", "gate": "e2e", "down": "e2e"}

        # ---- Old-style LM-loss layers: use SHARED hypernet + hook-based ----
        elif is_lm and calib_token_ids is not None and model_norm is not None:
            shared_hyp = copy.deepcopy(hypernet_template).to(DEVICE).float()
            if pretrained_state is not None:
                shared_hyp.load_state_dict(pretrained_state)
            shared_opt = torch.optim.AdamW(shared_hyp.parameters(), lr=ft_lr, weight_decay=0.01)

            subseq_indices = sorted(j for j in lm_loss_layer_set if j > li)
            subsequent_pruned = []
            for j in subseq_indices:
                if next(layers[j].parameters()).device != DEVICE:
                    layers[j] = layers[j].to(DEVICE)
                s_norms = {n: v.to(DEVICE) for n, v in comp_norms_all[j].items()}
                s_masks = _hard_masks_for_layer(
                    shared_hyp, layers[j], j, s_norms, dtype=torch.float16)
                subsequent_pruned.append((j, layers[j], s_masks))
                del s_norms
            lm_rows = max(50, 400 // max(1, 1 + len(subsequent_pruned)))
            lm_ft_nsamples = min(4, ft_nsamples)
            avg_lm = _last_layer_lm_loss_inner(
                layer, li, shared_hyp, shared_opt,
                inps[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
                comp_norms_gpu, model_norm, model_lm_head,
                last_layer_lm_inner_steps, lm_rows, tau,
                subsequent_pruned_layers=subsequent_pruned if subsequent_pruned else None)
            for _, _, sm in subsequent_pruned:
                del sm
            del subsequent_pruned

            # Apply shared hypernet hard masks
            pred_masks = _hard_masks_for_layer(
                shared_hyp, layer, li, comp_norms_gpu, dtype=torch.float32)
            agree_total_layer, agree_count_layer = 0, 0
            for name, proj in linears.items():
                wanda_idx = wanda_mask_to_pattern_idx(
                    wm[name].view(-1, m), shared_hyp.patterns)
                v5_idx = wanda_mask_to_pattern_idx(
                    pred_masks[name].view(-1, m), shared_hyp.patterns)
                agree_total_layer += (v5_idx == wanda_idx).sum().item()
                agree_count_layer += v5_idx.numel()
            # V5 recon
            v5_recon_total = 0.0
            with torch.no_grad():
                for j in range(ft_nsamples):
                    ci_dict, _ = collect_component_inputs(
                        layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                    for name, proj in linears.items():
                        w = proj.weight.detach().float()
                        x = ci_dict.pop(name).float()
                        dense = nn.functional.linear(x, w, proj.bias)
                        pruned = nn.functional.linear(
                            x, (w * pred_masks[name]).to(x.dtype), proj.bias)
                        v5_recon_total += nn.functional.mse_loss(pruned, dense).item() / len(linears)
            v5_recon_total /= ft_nsamples
            # Apply masks in place
            with torch.no_grad():
                for name, proj in linears.items():
                    w = proj.weight.data.float()
                    proj.weight.data = (w * pred_masks[name]).to(proj.weight.dtype)
            del shared_hyp, shared_opt, pred_masks
            gc.collect(); torch.cuda.empty_cache()
            max_rows_log = {"q": "LM", "gate": "LM", "down": "LM"}

        else:
            # ---- Standard layers: per-component recon FT ----
            # Collect comp_inputs for all 7 components (one dense forward per sample)
            comp_data = {}
            for j in range(ft_nsamples):
                ci_dict, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                with torch.no_grad():
                    for name, proj in linears.items():
                        x = ci_dict.pop(name)
                        w = proj.weight.detach().float()
                        b = proj.bias.float() if proj.bias is not None else None
                        dense = nn.functional.linear(x.float(), w, b).to(torch.float16)
                        comp_data.setdefault(name, []).append(
                            {"x": x.to(torch.float16), "dense": dense})

            # Process each component independently
            v5_recon_total = 0.0
            agree_total_layer, agree_count_layer = 0, 0
            max_rows_log = {}

        if not is_lm and not is_e2e:
         for name, proj in linears.items():
            ci = COMP_MAP[name]
            w = proj.weight.data.float()
            out_dim, in_dim = w.shape
            gpr = in_dim // m

            # Auto rows: target gpu_backward_budget_gb for hypernet backward.
            # ~7 KB per group for 256-hidden 4-layer MLP.
            bytes_per_row = gpr * 7000
            max_rows = min(out_dim, max(400, int(gpu_backward_budget_gb * 1e9 / max(1, bytes_per_row))))
            max_rows_log[name] = max_rows

            # Initialize per-component hypernet
            hypernet = copy.deepcopy(hypernet_template).to(DEVICE).float()
            if pretrained_state is not None:
                hypernet.load_state_dict(pretrained_state)

            norms = comp_norms_all[li][name].to(DEVICE)

            # Short per-component supervised refinement
            if per_comp_sup_steps > 0 and name in target_idx_all[li]:
                sup_opt = torch.optim.AdamW(hypernet.parameters(), lr=sup_lr, weight_decay=0.01)
                w_g_full = weight_to_groups(w)
                tgt = target_idx_all[li][name].long().to(DEVICE)
                inp_ng_full = make_grouped_norms(norms, out_dim)
                N = w_g_full.shape[0]
                for step in range(per_comp_sup_steps):
                    batch = min(50000, N)
                    idx = torch.randint(0, N, (batch,), device=DEVICE)
                    ef = _extra_feats(hypernet, w_g_full[idx], inp_ng_full[idx],
                                       idx.float(), gpr, out_dim)
                    sup_opt.zero_grad()
                    lo = hypernet.get_logits(
                        w_g_full[idx], li, ci, inp_norms_group=inp_ng_full[idx], **ef)
                    F.cross_entropy(lo, tgt[idx]).backward()
                    sup_opt.step()
                del sup_opt, tgt, w_g_full, inp_ng_full

            # Per-component recon FT with large row coverage
            ft_opt = torch.optim.AdamW(hypernet.parameters(), lr=ft_lr, weight_decay=0.01)
            for step in range(cascade_inner_steps):
                sample_idx = step % ft_nsamples
                x = comp_data[name][sample_idx]["x"].float()
                dense_out = comp_data[name][sample_idx]["dense"].float()

                R = min(max_rows, out_dim)
                rs = random.randint(0, out_dim - R)
                re_ = rs + R
                w_rows = w[rs:re_]
                w_gc = w_rows.contiguous().view(-1, m)
                inp_ng_R = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
                ef = _extra_feats(hypernet, w_gc, inp_ng_R,
                                   torch.arange(rs * gpr, re_ * gpr, device=DEVICE),
                                   gpr, out_dim)
                # Conditional residual logits
                pb_rl = None
                if wanda_residual_alpha > 0 and name in target_idx_all[li]:
                    wanda_idx_c = target_idx_all[li][name][
                        rs * gpr : re_ * gpr].long().to(DEVICE)
                    pb_rl = wanda_residual_alpha * F.one_hot(wanda_idx_c, 6).float()
                ft_opt.zero_grad()
                mask_g = hypernet.get_mask(
                    w_gc, li, ci, tau=tau, inp_norms_group=inp_ng_R,
                    prior_bias=pb_rl, **ef)
                mask_r = mask_g.view(R, in_dim)
                pr = nn.functional.linear(x, (w_rows * mask_r).to(x.dtype))
                dr = dense_out[:, :, rs:re_]
                nn.functional.mse_loss(pr, dr).backward()
                ft_opt.step()
                del w_rows, w_gc, inp_ng_R, mask_g, mask_r, pr, dr
            del ft_opt

            # Hard mask + apply
            with torch.no_grad():
                w_g = weight_to_groups(w)
                inp_ng = make_grouped_norms(norms, out_dim)
                all_idx = []
                for s in range(0, w_g.shape[0], 50000):
                    e = min(s + 50000, w_g.shape[0])
                    ef = _extra_feats(hypernet, w_g[s:e], inp_ng[s:e],
                                       torch.arange(s, e, device=DEVICE), gpr, out_dim)
                    lo = hypernet.get_logits(
                        w_g[s:e], li, ci, inp_norms_group=inp_ng[s:e], **ef)
                    all_idx.append(lo.argmax(-1))
                idx = torch.cat(all_idx, 0)
                mask = hypernet.patterns[idx].view(w.shape)

                wanda_idx = wanda_mask_to_pattern_idx(
                    wm[name].view(-1, m), hypernet.patterns)
                agree_total_layer += (idx == wanda_idx).sum().item()
                agree_count_layer += idx.numel()

                comp_recon = 0.0
                for j in range(ft_nsamples):
                    x_e = comp_data[name][j]["x"].float()
                    d_e = comp_data[name][j]["dense"].float()
                    p_e = nn.functional.linear(x_e, (w * mask).to(x_e.dtype), proj.bias)
                    comp_recon += nn.functional.mse_loss(p_e, d_e).item()
                v5_recon_total += comp_recon / ft_nsamples / len(linears)

                proj.weight.data = (w * mask).to(proj.weight.dtype)

            del hypernet, norms, inp_ng, mask
            gc.collect(); torch.cuda.empty_cache()

        v5_recon_per_layer.append(v5_recon_total)
        agree_per_layer.append(agree_total_layer / max(1, agree_count_layer))

        # Propagate cascade
        for j in range(ncalib):
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0).to(DEVICE),
                    **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
        inps, outs = outs, inps

        layers[li] = layer.cpu()
        try:
            del comp_data
        except (NameError, UnboundLocalError):
            pass
        del wm, layer, linears
        gc.collect(); torch.cuda.empty_cache()

        if li % 2 == 0 or li == num_layers - 1:
            delta = (v5_recon_total - wanda_recon) / max(wanda_recon, 1e-12) * 100
            rows_str = "/".join(f"{max_rows_log.get(n, '?')}" for n in ["q","gate","down"])
            tag = "percomp+LM" if is_lm else "percomp"
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: {tag}  "
                  f"wanda={wanda_recon:.6f}  v5={v5_recon_total:.6f}  "
                  f"Δ={delta:+.1f}%  agree={agree_total_layer/max(1,agree_count_layer):.4f}  "
                  f"rows(q/gate/down)={rows_str}")

    return v5_recon_per_layer, prior_recon_per_layer, agree_per_layer


def cascade_consistent_block_ft(
    layers, num_layers, hypernet, optimizer_ft,
    inps_cascade, layer_kwargs, ncalib, ft_nsamples,
    comp_norms_all, block_inner_steps, rows_per_step, tau, t0,
    block_size=2, final_block_lm_loss=True,
    drop_norms_in_ft=False,
    calib_token_ids=None, model_norm=None, model_lm_head=None):
    """
    Block-level cascade-consistent FT.
    Splits layers into consecutive blocks of `block_size`. For each block:
      - Non-final: both layers' masks are trained jointly with
        block-output reconstruction loss.
      - Final: both layers' masks are trained with LM CE loss through
        the lm_head (analogous to K=block_size in the single-layer study).
    After each block, hard V5 masks are applied in-place to every layer in
    the block and the cascade is propagated through the block.
    """
    assert num_layers % block_size == 0, \
        f"num_layers ({num_layers}) must be divisible by block_size ({block_size})"
    n_blocks = num_layers // block_size

    v5_recon_per_layer = [0.0] * num_layers
    prior_recon_per_layer = [0.0] * num_layers
    agree_per_layer = [1.0] * num_layers

    inps = inps_cascade
    outs = torch.zeros_like(inps)

    print(f"[{(time.time()-t0):.0f}s] BLOCK FT: {n_blocks} blocks of size {block_size}, "
          f"{block_inner_steps} inner steps each, rows_per_step={rows_per_step}, "
          f"drop_norms={drop_norms_in_ft}")

    for block_idx in range(n_blocks):
        li_start = block_idx * block_size
        li_indices = list(range(li_start, li_start + block_size))
        is_final = (block_idx == n_blocks - 1) and final_block_lm_loss

        # Load all layers in the block to GPU
        for li in li_indices:
            if next(layers[li].parameters()).device != DEVICE:
                layers[li] = layers[li].to(DEVICE)

        block_comp_norms_gpu = {
            li: {n: v.to(DEVICE) for n, v in comp_norms_all[li].items()}
            for li in li_indices
        }

        # Scale rows_per_step for memory safety. Block mode trains block_size
        # layers jointly — both hypernet backward and layer activations scale
        # roughly linearly with block_size × rows. Empirically (smoke peaks at
        # 17 GB with eff_rows=100, block_size=2), the safe envelope on 32 GB
        # is:  non-final uses rows_per_step // (2*block_size), final LM uses
        # rows_per_step // (3*block_size).  For rows_per_step=400 the
        # effective per-layer row counts become 100 (non-final) and 66 (LM).
        if is_final:
            eff_rows = max(50, rows_per_step // (3 * block_size))
        else:
            eff_rows = max(50, rows_per_step // (2 * block_size))

        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated() / 1e9

        if is_final:
            if calib_token_ids is None or model_norm is None or model_lm_head is None:
                raise ValueError("Final block needs calib_token_ids, model_norm, model_lm_head")
            block_loss = _block_lm_loss_inner(
                layers, li_indices, hypernet, optimizer_ft,
                inps[:ft_nsamples], calib_token_ids, layer_kwargs,
                block_comp_norms_gpu, model_norm, model_lm_head,
                block_inner_steps, eff_rows, tau,
                drop_norms_in_ft=drop_norms_in_ft)
            block_type = "LM"
        else:
            block_loss = _block_recon_inner(
                layers, li_indices, hypernet, optimizer_ft,
                inps[:ft_nsamples], layer_kwargs,
                block_comp_norms_gpu,
                block_inner_steps, eff_rows, tau,
                drop_norms_in_ft=drop_norms_in_ft)
            block_type = "recon"

        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        # Compute wanda baseline recon and V5 recon per layer in the block
        # (for reporting). These use the cascaded inps entering the block.
        for idx_in_block, li in enumerate(li_indices):
            layer = layers[li]
            linears = get_llama_linears(layer)

            # Wanda baseline
            wm, _, _, _ = compute_wanda_masks(layer, inps, ncalib, layer_kwargs, DEVICE)
            r_wanda = 0.0
            r_v5 = 0.0
            with torch.no_grad():
                hard_masks = _hard_masks_for_layer(
                    hypernet, layer, li, block_comp_norms_gpu[li],
                    dtype=torch.float32, drop_norms=drop_norms_in_ft)
                agree_total, agree_count = 0, 0
                patterns_gpu = hypernet.patterns
                for name, proj in linears.items():
                    wanda_idx = wanda_mask_to_pattern_idx(
                        wm[name].view(-1, 4), patterns_gpu)
                    # V5 argmax idx (back out from hard_masks)
                    # Simpler: recompute from logits
                    w = proj.weight.data.float()
                    w_g = weight_to_groups(w)
                    inp_ng = make_grouped_norms(
                        block_comp_norms_gpu[li][name], w.shape[0])
                    if drop_norms_in_ft:
                        inp_ng = torch.zeros_like(inp_ng)
                    all_idx = []
                    for s in range(0, w_g.shape[0], 50000):
                        e = min(s + 50000, w_g.shape[0])
                        lo = hypernet.get_logits(
                            w_g[s:e], li, COMP_MAP[name],
                            inp_norms_group=inp_ng[s:e])
                        all_idx.append(lo.argmax(-1))
                    v5_idx = torch.cat(all_idx, 0)
                    agree_total += (v5_idx == wanda_idx).sum().item()
                    agree_count += v5_idx.numel()

                # Compute per-layer recon on ft_nsamples
                for j in range(ft_nsamples):
                    inp_s = inps[j].unsqueeze(0).to(DEVICE)
                    comp_inputs, _ = collect_component_inputs(
                        layer, inp_s, layer_kwargs, DEVICE)
                    for name, proj in linears.items():
                        w = proj.weight.detach().float()
                        x = comp_inputs.pop(name).float()
                        dense = nn.functional.linear(x, w, proj.bias)
                        pr_w = nn.functional.linear(
                            x, (w * wm[name]).to(x.dtype), proj.bias)
                        pr_v = nn.functional.linear(
                            x, (w * hard_masks[name]).to(x.dtype), proj.bias)
                        r_wanda += nn.functional.mse_loss(pr_w, dense).item() / len(linears)
                        r_v5 += nn.functional.mse_loss(pr_v, dense).item() / len(linears)
                r_wanda /= ft_nsamples
                r_v5 /= ft_nsamples

                # Apply V5 hard mask in place
                for name, proj in linears.items():
                    w = proj.weight.data.float()
                    proj.weight.data = (w * hard_masks[name]).to(proj.weight.dtype)

            prior_recon_per_layer[li] = r_wanda
            v5_recon_per_layer[li] = r_v5
            agree_per_layer[li] = agree_total / max(1, agree_count)
            del wm, hard_masks

        # Propagate cascade through the pruned block (each layer call keeps
        # the batch dim; strip it just before CPU offload).
        for j in range(ncalib):
            with torch.no_grad():
                h = inps[j].unsqueeze(0).to(DEVICE)
                for li in li_indices:
                    h = layers[li](h, **kwargs_to_device(layer_kwargs, DEVICE))
                outs[j] = h[0].cpu()
        inps, outs = outs, inps

        # Move block layers to CPU
        for li in li_indices:
            layers[li] = layers[li].cpu()
        del block_comp_norms_gpu
        gc.collect(); torch.cuda.empty_cache()

        # Log
        li_str = f"L{li_indices[0]}-L{li_indices[-1]}"
        deltas = [
            f"L{li}: Δ={(v5_recon_per_layer[li]-prior_recon_per_layer[li])/max(prior_recon_per_layer[li],1e-12)*100:+.1f}%"
            for li in li_indices
        ]
        print(f"[{(time.time()-t0):.0f}s]   block {block_idx} ({li_str}, {block_type}): "
              f"loss={block_loss:.6f} rows={eff_rows} "
              f"mem_before={mem_before:.2f}GB peak={peak_mem:.2f}GB "
              f"[{', '.join(deltas)}]")

    return v5_recon_per_layer, prior_recon_per_layer, agree_per_layer


def cascade_consistent_ft(
    layers, num_layers, hypernet, optimizer_ft,
    inps_cascade, layer_kwargs, ncalib, ft_nsamples,
    comp_norms_all, inner_steps_per_layer, rows_per_step, tau,
    t0, prior_transfer=False, prior_gamma0=1.0, prior_alpha=0.012,
    prior_beta=10.0,
    skip_boundary_layers=False, last_layer_lm_loss=False,
    last_layer_lm_inner_steps=200,
    lm_loss_last_k_layers=1,
    dense_layer_indices=None,
    drop_norms_in_ft=False,
    wanda_residual_alpha=0.0,
    target_idx_all=None,
    lm_memory_mode="default",
    lm_loss_seq_chunks=1,
    fixed_rows_count=0,
    fixed_rows_pos="first",
    wanda_masks_all=None,
    calib_token_ids=None, model_norm=None, model_lm_head=None,
    hypernet_type="mlp", deploy_both_ends=False,
    comp_weights_all=None, per_layer_alpha=False, alpha_schedule="linear_decay",
    train_on_compensated=False):
    """
    Sequential layer-by-layer cascade-consistent fine-tuning.

    For each layer in order:
      1. Move layer to GPU (with current weights — these are the original
         pre-prune weights, since main() restored them after wanda propagation).
      2. Use the rolling cascade `inps_cascade` (which already reflects V5
         hard masks applied to layers 0..li-1) as the layer's inputs.
      3. Optionally compute the paper's prior logit bias once for this layer.
      4. Run `inner_steps_per_layer` stochastic recon-loss FT steps using
         precomputed (x, dense_out). If prior_transfer is enabled, the bias
         is added to hypernet logits with a decaying gamma(step).
      5. Compute the V5 hard mask for the layer (no prior bias at hard time).
      6. Apply the hard mask in place.
      7. Forward through the now-pruned layer for ALL ncalib samples to
         produce the new `inps_cascade` for the next layer.
      8. Move layer to CPU.

    Returns: (v5_recon_per_layer, prior_recon_per_layer, agree_per_layer)
    where prior_recon_per_layer[li] is the wanda mask × V5-cascaded inputs
    baseline at the moment we visit layer li (so it's directly comparable
    to v5_recon_per_layer[li]).

    Side effects: layers' weights are V5-masked in place.
    """
    from models.sparse_prior import compute_prior_logit_bias

    v5_recon_per_layer = []
    prior_recon_per_layer = []
    agree_per_layer = []

    inps = inps_cascade  # rolling [ncalib, seqlen, hidden] CPU fp16
    outs = torch.zeros_like(inps)

    if dense_layer_indices is not None:
        boundary_set = set(int(x) for x in dense_layer_indices)
    elif skip_boundary_layers:
        boundary_set = {0, num_layers - 1}
    else:
        boundary_set = set()
    # Index of the last layer that DOES get pruned (used by last-layer LM loss)
    last_pruned_idx = (num_layers - 2) if skip_boundary_layers else (num_layers - 1)
    # Set of pruned layer indices that should use LM-loss FT (the last K of them)
    if last_layer_lm_loss and lm_loss_last_k_layers > 0:
        # All pruned layer indices, sorted ascending; take the LAST K
        all_pruned = [j for j in range(num_layers) if j not in boundary_set]
        lm_loss_layer_set = set(all_pruned[-lm_loss_last_k_layers:])
    else:
        lm_loss_layer_set = set()

    for li in range(num_layers):
        layer = layers[li].to(DEVICE)
        linears = get_llama_linears(layer)

        # ---- (0) Boundary layer: stays dense, no FT, just propagate ----
        if li in boundary_set:
            v5_recon_per_layer.append(0.0)
            prior_recon_per_layer.append(0.0)
            agree_per_layer.append(1.0)
            for j in range(ncalib):
                with torch.no_grad():
                    outs[j] = layer(
                        inps[j].unsqueeze(0).to(DEVICE),
                        **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
            inps, outs = outs, inps
            layers[li] = layer.cpu()
            del layer, linears
            gc.collect(); torch.cuda.empty_cache()
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: cascade  "
                  f"DENSE (boundary)")
            continue

        # ---- Compute per-layer alpha ----
        if per_layer_alpha and wanda_residual_alpha > 0:
            if alpha_schedule == "linear_decay":
                alpha_l = wanda_residual_alpha * (1.0 - 0.5 * li / max(num_layers - 1, 1))
            else:
                alpha_l = wanda_residual_alpha
        else:
            alpha_l = wanda_residual_alpha

        # ---- (a) Wanda mask + recon at this point in the V5 cascade ----
        wm, _, _, _ = compute_wanda_masks(layer, inps, ncalib, layer_kwargs, DEVICE)
        # Local wanda recon vs ft_nsamples (using current cascaded inputs)
        wanda_recon = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                comp_inputs, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = comp_inputs.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * wm[name]).to(x.dtype), proj.bias)
                    wanda_recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        wanda_recon /= ft_nsamples
        prior_recon_per_layer.append(wanda_recon)

        # ---- (b) Optional prior logit bias ----
        prior_biases = None
        if prior_transfer:
            patterns = hypernet.patterns
            prior_biases = {}
            for name, proj in linears.items():
                norms = comp_norms_all[li][name].to(DEVICE)
                w_fp32 = proj.weight.detach().float()
                pb = compute_prior_logit_bias(w_fp32, norms, patterns,
                                                beta=prior_beta)
                prior_biases[name] = pb  # [N_groups, num_patterns]
                del norms, w_fp32

        # ---- (c) Precompute (x, dense_out) for ft_nsamples (fp16) ----
        precomp = []
        for j in range(ft_nsamples):
            inp_sample = inps[j].unsqueeze(0).to(DEVICE)
            comp_inputs, _ = collect_component_inputs(
                layer, inp_sample, layer_kwargs, DEVICE)
            per_x, per_dense = {}, {}
            with torch.no_grad():
                for name, proj in linears.items():
                    x = comp_inputs.pop(name)
                    if train_on_compensated and comp_weights_all and name in comp_weights_all[li]:
                        w = comp_weights_all[li][name].to(DEVICE).float()
                    else:
                        w = proj.weight.detach().float()
                    b = proj.bias.float() if proj.bias is not None else None
                    dense = nn.functional.linear(x.float(), w, b).to(torch.float16)
                    per_x[name] = x.contiguous().to(torch.float16)
                    per_dense[name] = dense.contiguous()
            precomp.append({"x": per_x, "dense": per_dense})

        comp_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[li].items()}

        # ---- (d) Inner FT steps ----
        n_comp = len(linears)
        m = 4

        use_lm_loss_for_this_layer = (
            li in lm_loss_layer_set
            and calib_token_ids is not None
            and model_norm is not None and model_lm_head is not None)

        if use_lm_loss_for_this_layer:
            # Free precomp to make room for LM-loss inner's large memory.
            # We'll recompute it after the inner loop for V5 recon eval.
            del precomp
            gc.collect(); torch.cuda.empty_cache()

            extra_dense = []
            if skip_boundary_layers and li == num_layers - 2:
                # The final transformer layer is dense; we must forward
                # through it before lm_head.
                last_dense_layer = layers[num_layers - 1].to(DEVICE)
                extra_dense = [(num_layers - 1, last_dense_layer)]

            # Subsequent PRUNED layers (the rest of the last-K group, j > i):
            # forward through them with their CURRENT hypernet hard masks
            # so the LM gradient flows back through them to the current layer.
            subseq_indices = sorted(j for j in lm_loss_layer_set if j > li)
            subsequent_pruned = []
            for j in subseq_indices:
                if next(layers[j].parameters()).device != DEVICE:
                    layers[j] = layers[j].to(DEVICE)
                s_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[j].items()}
                s_masks = _hard_masks_for_layer(
                    hypernet, layers[j], j, s_norms_gpu,
                    dtype=torch.float16, drop_norms=drop_norms_in_ft)
                subsequent_pruned.append((j, layers[j], s_masks))
                del s_norms_gpu

            # For the LM-loss inner loop, shrink rows_per_step proportional
            # to (1 + #subsequent_pruned) to keep total forward+backward
            # activation memory roughly constant across K values. With K=1
            # we use the full rows_per_step; with K=4 (visiting L28, 3
            # subsequents) we use rows_per_step // 4.
            lm_rows = max(50, rows_per_step // max(1, 1 + len(subsequent_pruned)))
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1e9
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: LM-loss inner loop "
                  f"({last_layer_lm_inner_steps} steps, rows={lm_rows}, "
                  f"{len(extra_dense)} extra dense layers, "
                  f"{len(subsequent_pruned)} subsequent pruned layers, "
                  f"GPU mem before={mem_before:.2f} GB)")
            # For LM-loss layers, cap samples at 4 (the focused-training
            # sweet spot). More diverse samples cause over-deviation from Wanda
            # because the CE gradient pushes the mask in many directions.
            lm_ft_nsamples = min(4, ft_nsamples)
            if lm_memory_mode == "hybrid_recon_lm":
                # Option 4: standard recon FT first, then short sequential LM
                # The standard recon was already done in the else branch below
                # for this layer. But with "hybrid_recon_lm", we enter HERE
                # (the is_lm branch). We need to do recon + short LM.
                # Do recon FT inline (same as the else branch):
                comp_norms_recon = {n: v for n, v in comp_norms_gpu.items()}
                precomp_r = []
                for j in range(ft_nsamples):
                    inp_s = inps[j].unsqueeze(0).to(DEVICE)
                    ci_r, _ = collect_component_inputs(layer, inp_s, layer_kwargs, DEVICE)
                    per_x, per_d = {}, {}
                    with torch.no_grad():
                        for nm, pr in linears.items():
                            x = ci_r.pop(nm)
                            w = pr.weight.detach().float()
                            b = pr.bias.float() if pr.bias is not None else None
                            d = nn.functional.linear(x.float(), w, b).to(torch.float16)
                            per_x[nm] = x.contiguous().to(torch.float16)
                            per_d[nm] = d.contiguous()
                    precomp_r.append({"x": per_x, "dense": per_d})
                # Standard recon inner (same steps as other layers)
                for step in range(inner_steps_per_layer):
                    s_idx = step % ft_nsamples
                    px, pd = precomp_r[s_idx]["x"], precomp_r[s_idx]["dense"]
                    optimizer_ft.zero_grad()
                    for nm, pr in linears.items():
                        c_idx = COMP_MAP[nm]
                        w = pr.weight.detach().float()
                        x = px[nm].float()
                        d_out = pd[nm].float()
                        nrm = comp_norms_gpu[nm]
                        od, id_ = w.shape
                        R = min(rows_per_step, od)
                        rs = random.randint(0, od - R)
                        re_ = rs + R
                        w_r = w[rs:re_]
                        w_gc = w_r.contiguous().view(-1, m)
                        gpr = id_ // m
                        inp_ng = nrm.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
                        if drop_norms_in_ft:
                            inp_ng = torch.zeros_like(inp_ng)
                        pb_c = None
                        if wanda_residual_alpha > 0 and target_idx_all and nm in target_idx_all[li]:
                            wi = target_idx_all[li][nm][rs*gpr:re_*gpr].long().to(DEVICE)
                            pb_c = wanda_residual_alpha * F.one_hot(wi, 6).float()
                        ef = _extra_feats(hypernet, w_gc, inp_ng,
                                           torch.arange(rs*gpr, re_*gpr, device=DEVICE), gpr, od)
                        mg = hypernet.get_mask(w_gc, li, c_idx, tau=tau,
                                               inp_norms_group=inp_ng, prior_bias=pb_c, **ef)
                        mr = mg.view(R, id_)
                        pr_out = nn.functional.linear(x, (w_r * mr).to(x.dtype))
                        dr = d_out[:, :, rs:re_]
                        (nn.functional.mse_loss(pr_out, dr) / len(linears)).backward()
                    optimizer_ft.step()
                del precomp_r
                gc.collect(); torch.cuda.empty_cache()
                # Then short sequential LM pass (100 steps, rows=100)
                avg_lm = _lm_loss_inner_sequential(
                    layer, li, hypernet, optimizer_ft,
                    inps[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
                    comp_norms_gpu, model_norm, model_lm_head,
                    min(100, last_layer_lm_inner_steps), 100, tau,
                    subsequent_pruned_layers=subsequent_pruned if subsequent_pruned else None,
                    wanda_residual_alpha=wanda_residual_alpha,
                    target_idx_li=target_idx_all[li] if target_idx_all else None,
                    accumulate_grad=True)
            elif lm_memory_mode in ("sequential", "accumulate"):
                avg_lm = _lm_loss_inner_sequential(
                    layer, li, hypernet, optimizer_ft,
                    inps[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
                    comp_norms_gpu, model_norm, model_lm_head,
                    last_layer_lm_inner_steps, lm_rows, tau,
                    subsequent_pruned_layers=subsequent_pruned if subsequent_pruned else None,
                    wanda_residual_alpha=wanda_residual_alpha,
                    target_idx_li=target_idx_all[li] if target_idx_all else None,
                    accumulate_grad=(lm_memory_mode == "accumulate"))
            else:
                avg_lm = _last_layer_lm_loss_inner(
                    layer, li, hypernet, optimizer_ft,
                    inps[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
                    comp_norms_gpu, model_norm, model_lm_head,
                    last_layer_lm_inner_steps, lm_rows, tau,
                    extra_dense_layers=extra_dense if extra_dense else None,
                    subsequent_pruned_layers=subsequent_pruned if subsequent_pruned else None,
                    drop_norms_in_ft=drop_norms_in_ft,
                    seq_chunks=lm_loss_seq_chunks)
            peak_mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: peak GPU during "
                  f"LM-loss inner = {peak_mem:.2f} GB")
            if extra_dense:
                for li_d, l_d in extra_dense:
                    layers[li_d] = l_d.cpu()
            # Free subsequent layers' hard masks (the layers themselves stay
            # on GPU — they're still in lm_loss_layer_set, the next visit
            # needs them).
            for _, _, s_masks in subsequent_pruned:
                del s_masks
            del subsequent_pruned
            gc.collect(); torch.cuda.empty_cache()
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: LM avg loss = {avg_lm:.4f}")

            # Recompute precomp for V5 recon eval (freed earlier for memory)
            precomp = []
            for j in range(ft_nsamples):
                inp_sample = inps[j].unsqueeze(0).to(DEVICE)
                ci, _ = collect_component_inputs(
                    layer, inp_sample, layer_kwargs, DEVICE)
                per_x, per_dense = {}, {}
                with torch.no_grad():
                    for name2, proj2 in linears.items():
                        x2 = ci.pop(name2)
                        w2 = proj2.weight.detach().float()
                        b2 = proj2.bias.float() if proj2.bias is not None else None
                        dense2 = nn.functional.linear(
                            x2.float(), w2, b2).to(torch.float16)
                        per_x[name2] = x2.contiguous().to(torch.float16)
                        per_dense[name2] = dense2.contiguous()
                precomp.append({"x": per_x, "dense": per_dense})
        else:
            for step in range(inner_steps_per_layer):
                sample_idx = step % ft_nsamples
                px = precomp[sample_idx]["x"]
                pd = precomp[sample_idx]["dense"]
                gamma_t = (prior_gamma0 * math.exp(-prior_alpha * step)
                           if prior_transfer else 0.0)

                optimizer_ft.zero_grad()
                for name, proj in linears.items():
                    comp_idx = COMP_MAP[name]
                    w = proj.weight.detach().float()
                    x = px[name].float()
                    dense_out = pd[name].float()
                    norms = comp_norms_gpu[name]
                    if hasattr(hypernet, '_real_hessian_all') and hypernet._real_hessian_all:
                        hypernet._real_hessian = hypernet._real_hessian_all[li].get(name)
                    else:
                        hypernet._real_hessian = None

                    out_dim, in_dim = w.shape
                    if fixed_rows_count > 0:
                        R = min(fixed_rows_count, out_dim)
                        if fixed_rows_pos == "first":
                            rs = 0
                        elif fixed_rows_pos == "last":
                            rs = out_dim - R
                        elif fixed_rows_pos == "random":
                            rs = random.randint(0, out_dim - R) if out_dim > R else 0
                        else:
                            rs = 0
                    else:
                        R = min(rows_per_step, out_dim)
                        rs = random.randint(0, out_dim - R)
                    re_ = rs + R
                    w_rows = w[rs:re_]
                    w_gc = w_rows.contiguous().view(-1, m)
                    inp_ng = norms.unsqueeze(0).expand(R, -1).contiguous().view(-1, m)
                    if drop_norms_in_ft:
                        inp_ng = torch.zeros_like(inp_ng)

                    gpr = in_dim // m
                    pb_chunk = None
                    if prior_biases is not None and gamma_t > 1e-12:
                        pb_full = prior_biases[name]
                        pb_chunk = pb_full[rs * gpr : re_ * gpr] * gamma_t
                    # Conditional residual logits: constant Wanda bias
                    if alpha_l > 0 and name in target_idx_all[li]:
                        wanda_idx_chunk = target_idx_all[li][name][
                            rs * gpr : re_ * gpr].long().to(DEVICE)
                        wanda_bias = alpha_l * F.one_hot(
                            wanda_idx_chunk, 6).float()
                        pb_chunk = wanda_bias if pb_chunk is None else pb_chunk + wanda_bias

                    ef = _extra_feats(
                        hypernet, w_gc, inp_ng,
                        torch.arange(rs * gpr, re_ * gpr, device=w_gc.device),
                        gpr, out_dim)
                    mask_g = hypernet.get_mask(
                        w_gc, li, comp_idx, tau=tau,
                        inp_norms_group=inp_ng, prior_bias=pb_chunk, **ef)
                    mask_r = mask_g.view(R, in_dim)
                    pr = nn.functional.linear(x, (w_rows * mask_r).to(x.dtype))
                    dr = dense_out[:, :, rs:re_]
                    rc = nn.functional.mse_loss(pr, dr)
                    cl = rc / n_comp
                    cl.backward()
                    del w, x, dense_out

                optimizer_ft.step()

        # ---- (e) Compute V5 hard masks (WITH residual bias if enabled) ----
        # In fixed-rows mode, only rows in [rs_fix, re_fix) come from the
        # hypernet; all other rows reuse the stored Wanda hard mask.
        pred_masks = {}
        agree_total, agree_count = 0, 0
        with torch.no_grad():
            patterns_gpu = hypernet.patterns
            for name, proj in linears.items():
                if hasattr(hypernet, '_real_hessian_all') and hypernet._real_hessian_all:
                    hypernet._real_hessian = hypernet._real_hessian_all[li].get(name)
                else:
                    hypernet._real_hessian = None
                w = proj.weight.data.float()
                out_dim_e, in_dim_e = w.shape
                gpr_e = in_dim_e // 4
                w_g = weight_to_groups(w)
                inp_ng_full = make_grouped_norms(comp_norms_gpu[name], out_dim_e)
                if drop_norms_in_ft:
                    inp_ng_full = torch.zeros_like(inp_ng_full)
                # Wanda residual bias for hard mask eval
                wanda_pb = None
                if alpha_l > 0 and target_idx_all and name in target_idx_all[li]:
                    wi = target_idx_all[li][name].long().to(w_g.device)
                    wanda_pb = alpha_l * F.one_hot(wi, 6).float()
                all_idx = []
                _hm_chunk = (50000 // gpr_e) * gpr_e if hypernet_type in ("cnn", "cnn2d") else 50000
                if _hm_chunk == 0:
                    _hm_chunk = gpr_e
                for s in range(0, w_g.shape[0], _hm_chunk):
                    e = min(s + _hm_chunk, w_g.shape[0])
                    ef = _extra_feats(
                        hypernet, w_g[s:e], inp_ng_full[s:e],
                        torch.arange(s, e, device=w_g.device), gpr_e, out_dim_e)
                    pb = wanda_pb[s:e] if wanda_pb is not None else None
                    lo = hypernet.get_logits(
                        w_g[s:e], li, COMP_MAP[name],
                        inp_norms_group=inp_ng_full[s:e], prior_bias=pb, **ef)
                    all_idx.append(lo.argmax(-1))
                idx = torch.cat(all_idx, 0)
                mask_hn = patterns_gpu[idx].view(w.shape)

                if (fixed_rows_count > 0 and wanda_masks_all is not None
                        and name in wanda_masks_all[li]
                        and fixed_rows_pos in ("first", "last")
                        and deploy_both_ends):
                    # Deploy hypernet to BOTH first-R and last-R rows
                    R_fix = min(fixed_rows_count, out_dim_e)
                    wanda_mask = wanda_masks_all[li][name].to(
                        mask_hn.device, dtype=mask_hn.dtype)
                    if out_dim_e <= 2 * R_fix:
                        mask = mask_hn
                    else:
                        parts = [mask_hn[:R_fix],
                                 wanda_mask[R_fix:out_dim_e - R_fix],
                                 mask_hn[out_dim_e - R_fix:]]
                        mask = torch.cat(parts, dim=0)
                elif (fixed_rows_count > 0 and wanda_masks_all is not None
                        and name in wanda_masks_all[li]
                        and fixed_rows_pos in ("first", "last")):
                    R_fix = min(fixed_rows_count, out_dim_e)
                    rs_fix = 0 if fixed_rows_pos == "first" else (out_dim_e - R_fix)
                    re_fix = rs_fix + R_fix
                    wanda_mask = wanda_masks_all[li][name].to(
                        mask_hn.device, dtype=mask_hn.dtype)
                    parts = []
                    if rs_fix > 0:
                        parts.append(wanda_mask[:rs_fix])
                    parts.append(mask_hn[rs_fix:re_fix])
                    if re_fix < out_dim_e:
                        parts.append(wanda_mask[re_fix:])
                    mask = torch.cat(parts, dim=0)
                else:
                    # Full hypernet deployment (all rows) — used when
                    # fixed_rows_pos == "random" or when fixed_rows_count == 0
                    mask = mask_hn
                pred_masks[name] = mask
                wanda_idx = wanda_mask_to_pattern_idx(
                    wm[name].view(-1, 4), patterns_gpu)
                agree_total += (idx == wanda_idx).sum().item()
                agree_count += idx.numel()

        # ---- (f) V5 recon vs cascaded inputs (using same precomp) ----
        v5_recon = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                px = precomp[j]["x"]
                pd = precomp[j]["dense"]
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = px[name].float()
                    dense = pd[name].float()
                    pruned = nn.functional.linear(
                        x, (w * pred_masks[name]).to(x.dtype), proj.bias)
                    v5_recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        v5_recon /= ft_nsamples
        v5_recon_per_layer.append(v5_recon)
        agree_per_layer.append(agree_total / agree_count)

        # ---- (g) Apply hard V5 mask in place + propagate cascade ----
        with torch.no_grad():
            for name, proj in linears.items():
                if comp_weights_all and name in comp_weights_all[li]:
                    w = comp_weights_all[li][name].to(DEVICE).float()
                else:
                    w = proj.weight.data.float()
                proj.weight.data = (w * pred_masks[name]).to(proj.weight.dtype)
        for j in range(ncalib):
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0).to(DEVICE),
                    **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
        inps, outs = outs, inps

        # ---- (h) Cleanup ----
        layers[li] = layer.cpu()
        del precomp, comp_norms_gpu, prior_biases, pred_masks, wm, layer, linears
        gc.collect(); torch.cuda.empty_cache()

        if li % 2 == 0 or li == num_layers - 1:
            delta = (v5_recon - wanda_recon) / max(wanda_recon, 1e-12) * 100
            print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: cascade  "
                  f"wanda={wanda_recon:.6f}  v5={v5_recon:.6f}  "
                  f"Δ={delta:+.1f}%  agree={agree_total/agree_count:.4f}")

    return v5_recon_per_layer, prior_recon_per_layer, agree_per_layer


def apply_wanda_masks_inplace(model, wanda_masks_all, device):
    """Apply stored Wanda hard masks to all layers in-place."""
    layers = model.model.layers
    with torch.no_grad():
        for li, layer in enumerate(layers):
            layer.to(device)
            linears = get_llama_linears(layer)
            for name, proj in linears.items():
                mask = wanda_masks_all[li][name].to(device)
                proj.weight.data = (proj.weight.data.float() * mask).to(proj.weight.dtype)
            layers[li] = layer.cpu()
            torch.cuda.empty_cache()


def scalar_ft_pass(
    layers, num_layers, orig_states, inps_start, layer_kwargs, ncalib,
    ft_nsamples, inner_steps, lr, DEVICE, t0,
    boundary_set=None, m=4):
    """Per-layer group-wise learnable scalar finetune on top of the final
    pruned weights.

    For each non-boundary layer, introduce learnable scalars
        s ∈ [out_dim, groups_per_row]
    that multiply each group of ``m`` weights by a single factor. Train to
    match the DENSE target ``linear(x, w_orig)`` on the cascade inputs
    (which reflect upstream scalar-adjusted layers via rolling propagation).

    After convergence the scalars are folded into the weights in place:
        w_final = w_pruned * s_expanded
    which keeps the 2:4 mask structure (multiplying by a scalar does not
    change zero entries) but rescales the kept weights per group.

    Returns the cascaded inputs after the final layer (or None for brevity).
    """
    boundary_set = set(boundary_set or [])
    inps = inps_start  # [ncalib, seqlen, hidden] fp16 CPU
    outs = torch.zeros_like(inps)

    # get_llama_linears returns short names {q,k,v,o,gate,up,down}; the layer
    # state_dict uses full module paths with the `_proj` suffix.
    _NAME_TO_SUFFIX = {
        "q": "q_proj.weight",
        "k": "k_proj.weight",
        "v": "v_proj.weight",
        "o": "o_proj.weight",
        "gate": "gate_proj.weight",
        "up": "up_proj.weight",
        "down": "down_proj.weight",
    }
    def _find_weight_key(orig_sd, name):
        suffix = _NAME_TO_SUFFIX.get(name, f"{name}.weight")
        for k in orig_sd:
            if k.endswith(suffix):
                return k
        return None

    for li in range(num_layers):
        layer = layers[li].to(DEVICE)
        linears = get_llama_linears(layer)

        if li in boundary_set:
            # Dense layer: no scalar FT, just propagate.
            for j in range(ncalib):
                with torch.no_grad():
                    outs[j] = layer(
                        inps[j].unsqueeze(0).to(DEVICE),
                        **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
            inps, outs = outs, inps
            layers[li] = layer.cpu()
            del layer, linears
            gc.collect(); torch.cuda.empty_cache()
            if li % 8 == 0 or li == num_layers - 1:
                print(f"[{(time.time()-t0):.0f}s]   scalar-ft L{li:2d} (boundary dense, skipped)")
            continue

        # Load dense weights (for targets) lazily per component.
        orig_sd = orig_states[li]

        # Precompute (x, dense_target) per FT sample.
        precomp = []
        for j in range(ft_nsamples):
            inp_sample = inps[j].unsqueeze(0).to(DEVICE)
            comp_inputs, _ = collect_component_inputs(
                layer, inp_sample, layer_kwargs, DEVICE)
            per_x, per_dense = {}, {}
            with torch.no_grad():
                for name, proj in linears.items():
                    x = comp_inputs.pop(name)
                    wkey = _find_weight_key(orig_sd, name)
                    w_orig = orig_sd[wkey].to(DEVICE).float()
                    b = proj.bias.float() if proj.bias is not None else None
                    dense = nn.functional.linear(x.float(), w_orig, b).to(torch.float16)
                    per_x[name] = x.contiguous().to(torch.float16)
                    per_dense[name] = dense.contiguous()
                    del w_orig
            precomp.append({"x": per_x, "dense": per_dense})

        # Create learnable scalars, initialized to 1.0.
        scalars = {}
        for name, proj in linears.items():
            out_dim, in_dim = proj.weight.shape
            gpr = in_dim // m
            scalars[name] = nn.Parameter(
                torch.ones(out_dim, gpr, device=DEVICE, dtype=torch.float32))

        optim = torch.optim.Adam(list(scalars.values()), lr=lr)

        initial_loss = None
        final_loss = None
        for step in range(inner_steps):
            sample_idx = step % ft_nsamples
            px = precomp[sample_idx]["x"]
            pd = precomp[sample_idx]["dense"]
            optim.zero_grad()
            step_loss = 0.0
            n_comp = len(linears)
            for name, proj in linears.items():
                w_pruned = proj.weight.detach().float()
                s = scalars[name]
                s_expanded = s.repeat_interleave(m, dim=1)
                x = px[name].float()
                target = pd[name].float()
                pred = nn.functional.linear(x, (w_pruned * s_expanded).to(x.dtype))
                loss = nn.functional.mse_loss(pred, target) / n_comp
                loss.backward()
                step_loss += loss.item()
            optim.step()
            if initial_loss is None:
                initial_loss = step_loss
            final_loss = step_loss

        # Fold scalars into weights in place.
        with torch.no_grad():
            for name, proj in linears.items():
                w = proj.weight.data.float()
                s = scalars[name]
                s_expanded = s.repeat_interleave(m, dim=1)
                proj.weight.data = (w * s_expanded).to(proj.weight.dtype)

        # Propagate cascade with folded-in scalars.
        for j in range(ncalib):
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0).to(DEVICE),
                    **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
        inps, outs = outs, inps
        layers[li] = layer.cpu()
        del scalars, optim, precomp, layer, linears
        gc.collect(); torch.cuda.empty_cache()

        if li % 4 == 0 or li == num_layers - 1:
            reduce = ((final_loss or 0.0) / (initial_loss or 1e-12)) if initial_loss else 0.0
            print(f"[{(time.time()-t0):.0f}s]   scalar-ft L{li:2d} "
                  f"loss {initial_loss:.6f} → {final_loss:.6f}  "
                  f"({(1 - reduce) * 100:+.1f}%)")
    return inps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(cfg):
    t0 = time.time()

    # --- Config ---
    model_name = cfg["model"]["name_or_path"]
    ncalib = int(cfg["data"].get("num_samples", 128))
    seqlen = int(cfg["data"].get("seq_len", 2048))
    seed = int(cfg["data"].get("seed", 42))
    ncalib_dataset = cfg["data"].get("dataset_name", "wikitext2")

    attn_impl = cfg["model"].get("attn_implementation", "eager")
    use_layer_emb = bool(cfg["hypernet"].get("use_layer_emb", False))
    use_comp_emb = bool(cfg["hypernet"].get("use_comp_emb", False))
    hidden_dim = int(cfg["hypernet"].get("hidden_dim", 256))
    emb_dim = int(cfg["hypernet"].get("emb_dim", 64))
    use_row_pos = bool(cfg["hypernet"].get("use_row_pos", False))
    use_hessian_diag = bool(cfg["hypernet"].get("use_hessian_diag", False))
    use_real_hessian = bool(cfg["hypernet"].get("use_real_hessian", False))
    use_saliency_scores = bool(cfg["hypernet"].get("use_saliency_scores", False))
    hypernet_type = cfg["hypernet"].get("type", "mlp")
    cnn_channels = int(cfg["hypernet"].get("cnn_channels", 96))
    cnn_kernel_size = int(cfg["hypernet"].get("cnn_kernel_size", 7))
    cnn2d_channels = int(cfg["hypernet"].get("cnn2d_channels", 85))
    _k2d = cfg["hypernet"].get("cnn2d_kernel_size", 3)
    cnn2d_kernel_size = (int(_k2d[0]), int(_k2d[1])) if isinstance(_k2d, (list, tuple)) else int(_k2d)
    load_hypernet_path = cfg["hypernet"].get("load_hypernet_path", None)
    deploy_both_ends = bool(cfg["hypernet"].get("deploy_both_ends", False))

    sup_steps = int(cfg["training"].get("sup_steps", 6000))
    sup_lr = float(cfg["training"].get("sup_lr", 1e-3))
    ft_passes = int(cfg["training"].get("ft_passes", 3))
    ft_inner_steps = int(cfg["training"].get("ft_inner_steps", 100))
    ft_lr = float(cfg["training"].get("ft_lr", 3e-4))
    ft_nsamples = int(cfg["training"].get("ft_nsamples", 4))
    rows_per_step = int(cfg["training"].get("rows_per_step", 400))
    tau = float(cfg["training"].get("tau", 0.5))
    # New flags for the early-layer / prior follow-up study
    prior_source = cfg["training"].get("prior_source", "wanda")  # wanda | sparsegpt
    loss_weighting = cfg["training"].get("loss_weighting", "uniform")  # uniform | inverse_wanda | exp_decay
    exp_decay_tau = float(cfg["training"].get("exp_decay_tau", 8.0))
    freeze_layers_below = int(cfg["training"].get("freeze_layers_below", 0))
    # Cascade-consistent FT + paper sparse-prior-transfer flags
    ft_mode = cfg["training"].get("ft_mode", "joint")  # joint | cascade
    cascade_inner_steps = int(cfg["training"].get("cascade_inner_steps", 300))
    prior_transfer = bool(cfg["training"].get("prior_transfer", False))
    prior_gamma0 = float(cfg["training"].get("prior_gamma0", 1.0))
    prior_alpha = float(cfg["training"].get("prior_alpha", 0.012))
    prior_beta = float(cfg["training"].get("prior_beta", 10.0))
    # Boundary-layer skipping + special last-layer LM loss
    skip_boundary_layers = bool(cfg["training"].get("skip_boundary_layers", False))
    # Optional explicit list of layer indices to keep DENSE (overrides
    # skip_boundary_layers when set). Example: [0, 1, 30, 31] keeps the first
    # two and last two layers dense on a 32-layer model. When non-empty,
    # skip_boundary_layers is treated as True for downstream code paths.
    dense_layers_list = cfg["training"].get("dense_layers_list", None)
    last_layer_lm_loss = bool(cfg["training"].get("last_layer_lm_loss", False))
    last_layer_lm_inner_steps = int(cfg["training"].get("last_layer_lm_inner_steps", 200))
    # K = how many of the last pruned layers use LM-loss FT (default 1 = legacy
    # variant D). For K > 1, layers j > i in the same last-K group are forwarded
    # with their CURRENT hypernet hard masks (no grad) when fine-tuning layer i.
    lm_loss_last_k_layers = int(cfg["training"].get("lm_loss_last_k_layers", 1))
    # Pass zeros instead of the real per-component activation norms during FT
    # (and hard mask eval). Supervised pretraining still sees the real norms.
    drop_norms_in_ft = bool(cfg["training"].get("drop_norms_in_ft", False))
    drop_norms_always = bool(cfg["training"].get("drop_norms_always", False))
    if drop_norms_always:
        drop_norms_in_ft = True
    # Skip the global supervised Wanda-imitation pretraining stage entirely.
    # Combined with drop_norms_in_ft=True, the hypernet never sees real
    # activation norms — it's trained from random init via per-layer recon only.
    skip_supervised = bool(cfg["training"].get("skip_supervised", False))
    # Block-wise training. block_size=1 (default) = layer-by-layer cascade FT.
    # block_size=2 = groups of 2 consecutive layers trained jointly.
    block_size = int(cfg["training"].get("block_size", 1))
    block_inner_steps = int(cfg["training"].get("block_inner_steps", cascade_inner_steps))
    # Multi-pass cascade FT. cascade_passes=1 (default) = single sweep.
    cascade_passes = int(cfg["training"].get("cascade_passes", 1))
    use_weight_compensation = bool(cfg["training"].get("use_weight_compensation", False))
    compensated_propagation = bool(cfg["training"].get("compensated_propagation", False))
    fresh_obs_compensation = bool(cfg["training"].get("fresh_obs_compensation", False))
    train_on_compensated = bool(cfg["training"].get("train_on_compensated", False))
    # Group-wise learnable scalar finetune on pruned weights after cascade
    # FT (and after any fresh_obs_compensation). Trains one scalar per
    # group of m=4 weights per linear, initialized to 1, folded into the
    # weights after training. Keeps 2:4 sparsity exactly (scalars don't
    # touch zero entries).
    enable_scalar_ft = bool(cfg["training"].get("enable_scalar_ft", False))
    scalar_ft_steps = int(cfg["training"].get("scalar_ft_steps", 300))
    scalar_ft_lr = float(cfg["training"].get("scalar_ft_lr", 3.0e-4))
    per_layer_alpha = bool(cfg["training"].get("per_layer_alpha", False))
    alpha_schedule = cfg["training"].get("alpha_schedule", "linear_decay")
    # Per-layer hypernet: each layer gets its own hypernet (warm-initialized
    # from the previous layer). Eliminates shared-function interference.
    per_layer_hypernet = bool(cfg["training"].get("per_layer_hypernet", False))
    per_layer_sup_steps = int(cfg["training"].get("per_layer_sup_steps", 200))
    # Per-component hypernet: each of 32×7=224 components gets its own
    # hypernet. Processes one component at a time → much more rows per step
    # → lower gradient noise.
    per_component_hypernet = bool(cfg["training"].get("per_component_hypernet", False))
    per_comp_sup_steps = int(cfg["training"].get("per_comp_sup_steps", 50))
    # Conditional residual logits: add a CONSTANT (non-decaying) Wanda logit
    # bias during FT. The hypernet must output logits > alpha to override
    # Wanda's choice. alpha=0 (default) = disabled. alpha=10 = strong prior.
    wanda_residual_alpha = float(cfg["training"].get("wanda_residual_alpha", 0.0))
    # Hybrid design: use end-to-end LM-loss for layers >= lm_from_layer.
    # -1 (default) = disabled. 24 = per-comp recon L0-L23 + e2e LM L24-L31.
    lm_from_layer = int(cfg["training"].get("lm_from_layer", -1))
    # Memory-efficient LM-loss mode:
    # "default" = all 7 components in one backward (30 GB peak)
    # "sequential" = 1 component at a time, step per comp (Option 2, ~6-8 GB)
    # "accumulate" = 1 component at a time, accumulate grad (Option 3, ~6-8 GB)
    # "hybrid_recon_lm" = per-comp recon + short shared LM rows=100 (Option 4, ~10 GB)
    lm_memory_mode = cfg["training"].get("lm_memory_mode", "default")
    # LM-loss sequence chunking: split hidden along seq dim before norm +
    # lm_head + CE and backward per chunk with retain_graph=True. Caps
    # peak memory of the head/CE path. 1 (default) = no chunking.
    lm_loss_seq_chunks = int(cfg["training"].get("lm_loss_seq_chunks", 1))
    # Fixed-rows hypernet training: when count > 0, the inner FT loop and
    # hard-mask eval only touch a FIXED slice of rows per component.
    # Non-trained rows reuse the stored Wanda hard mask. pos ∈ {first, last}.
    fixed_rows_count = int(cfg["training"].get("fixed_rows_count", 0))
    fixed_rows_pos = cfg["training"].get("fixed_rows_pos", "first")
    # sup_fixed_rows: when True (and fixed_rows_count > 0), the Stage A
    # supervised Wanda-imitation loop samples groups ONLY from the same
    # fixed row slice that Stage B will train on. Default: False (Stage A
    # sees all rows, matching v5_shared_k2_residual2 behavior).
    sup_fixed_rows = bool(cfg["training"].get("sup_fixed_rows", False))
    # Wanda-everywhere, hypernet-only-on-last-layer variant: applies Wanda
    # masks to all layers below the last pruned one, then fine-tunes the
    # hypernet on just the last layer (supervised + LM loss).
    train_last_layer_only = bool(cfg["training"].get("train_last_layer_only", False))

    save_dir = cfg["output"].get("save_dir", "./outputs/v5_m1")
    wanda_dir = cfg["output"].get("wanda_dir", save_dir + "_wanda_ref")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(wanda_dir, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)

    # --- Load model + tokenizer + calibration ---
    print(f"[{(time.time()-t0):.0f}s] Loading model {model_name}")
    load_kwargs = dict(dtype=torch.float16, low_cpu_mem_usage=True)
    if attn_impl != "eager":
        load_kwargs["attn_implementation"] = attn_impl
        print(f"[{(time.time()-t0):.0f}s] Using attention: {attn_impl}")
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.seqlen = model.config.max_position_embeddings
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    tokenizer_name = cfg["model"].get("tokenizer", model_name)
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
    except (ValueError, ImportError):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    print(f"[{(time.time()-t0):.0f}s] Loading calibration ({ncalib_dataset}, "
          f"n={ncalib}, seqlen={seqlen})")
    trainloader, testenc = get_loaders(
        ncalib_dataset, nsamples=ncalib, seed=seed, seqlen=seqlen, tokenizer=tokenizer)

    # Capture original token IDs (used for LM-loss variants).
    # trainloader is a list of (input_ids[1, seqlen], target_ids[1, seqlen]).
    calib_token_ids = None
    if last_layer_lm_loss or lm_from_layer >= 0:
        calib_token_ids = torch.cat(
            [b[0] for b in trainloader[:ncalib]], dim=0).to(torch.int64)
        print(f"[{(time.time()-t0):.0f}s] Captured calibration token IDs "
              f"shape={tuple(calib_token_ids.shape)}")

    inps, layer_kwargs = prepare_calibration_input(
        model, trainloader, DEVICE, nsamples=ncalib)
    layer_kwargs.pop("past_key_values", None)
    layer_kwargs["use_cache"] = False
    for k, v in layer_kwargs.items():
        if isinstance(v, torch.Tensor):
            layer_kwargs[k] = v.detach().cpu()
        elif isinstance(v, tuple):
            layer_kwargs[k] = tuple(
                t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in v)

    layers = model.model.layers
    num_layers = len(layers)
    print(f"[{(time.time()-t0):.0f}s] {num_layers} decoder layers")

    # --- Phase A: Save original weights for all layers (CPU) ---
    print(f"[{(time.time()-t0):.0f}s] Snapshotting original layer weights (CPU)")
    orig_states = [copy.deepcopy(layers[li].state_dict()) for li in range(num_layers)]

    # If cascade-consistent FT will run later, save a copy of the fresh
    # layer-0 inputs (the wanda propagation below overwrites `inps`).
    inps_for_cascade = None
    if ft_mode == "cascade":
        inps_for_cascade = inps.clone().to(torch.float16).cpu()
        print(f"[{(time.time()-t0):.0f}s] Saved fresh layer-0 inputs for "
              f"cascade-consistent FT  (~{inps_for_cascade.element_size() * inps_for_cascade.numel() / 1e9:.1f} GB CPU)")

    # --- Phase B: Propagate with prior pruning, collect per-layer snapshots ---
    print(f"[{(time.time()-t0):.0f}s] Propagating through layers with "
          f"{prior_source.upper()} pruning")
    if prior_source == "sparsegpt":
        prior_mask_fn = compute_sparsegpt_masks
    elif prior_source == "wanda":
        prior_mask_fn = compute_wanda_masks
    else:
        raise ValueError(f"unknown prior_source: {prior_source}")
    patterns_cpu = V5HyperNet(num_layers=num_layers).patterns  # [6,4]
    outs = torch.zeros_like(inps)

    wanda_masks_all = []   # list over layers, each {name: bool tensor on CPU}
    comp_norms_all = []    # list over layers, each {name: fp32 tensor on CPU}
    comp_hessian_all = []  # list over layers, each {name: fp32 diag(H) on CPU}
    comp_weights_all = []  # list over layers, each {name: compensated weights on CPU}
    target_idx_all = []    # list over layers, each {name: int tensor on CPU}
    inps_per_layer = []    # list over layers: inps entering that layer (CPU, fp16)

    wanda_recon_per_layer = []

    boundary_set = set()
    if dense_layers_list is not None:
        boundary_set = set(int(x) for x in dense_layers_list)
        # Enable existing skip_boundary code paths downstream
        if not skip_boundary_layers and len(boundary_set) > 0:
            skip_boundary_layers = True
        print(f"[{(time.time()-t0):.0f}s] dense_layers_list set → "
              f"layers {sorted(boundary_set)} stay DENSE")
    elif skip_boundary_layers:
        boundary_set = {0, num_layers - 1}
        print(f"[{(time.time()-t0):.0f}s] skip_boundary_layers=True → "
              f"layers {sorted(boundary_set)} stay DENSE")

    for li in range(num_layers):
        layer = layers[li].to(DEVICE)
        linears = get_llama_linears(layer)

        # Save input snapshot for this layer (the cascaded inputs entering it)
        inps_per_layer.append(inps[:ft_nsamples].clone().cpu())

        if li in boundary_set:
            # Boundary layer: stays DENSE. Skip wanda mask computation
            # entirely. Push empty placeholders to keep list indices aligned.
            wanda_masks_all.append({})
            comp_norms_all.append({})
            comp_hessian_all.append({})
            comp_weights_all.append({})
            target_idx_all.append({})
            wanda_recon_per_layer.append(0.0)
            # Propagate cascade through this layer with original (dense) weights
            for j in range(ncalib):
                with torch.no_grad():
                    outs[j] = layer(
                        inps[j].unsqueeze(0).to(DEVICE),
                        **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
            inps, outs = outs, inps
            layers[li] = layer.cpu()
            del layer, linears
            gc.collect(); torch.cuda.empty_cache()
            if li % 4 == 0 or li == num_layers - 1:
                print(f"[{(time.time()-t0):.0f}s]   propagated layer {li:2d}  "
                      f"(DENSE, boundary)")
            continue

        wm, cn, hdiag, cw = prior_mask_fn(layer, inps, ncalib, layer_kwargs, DEVICE)

        # Baseline reconstruction loss for Wanda mask (on FT samples only)
        recon_sum = 0.0
        with torch.no_grad():
            for j in range(ft_nsamples):
                comp_inputs, _ = collect_component_inputs(
                    layer, inps[j].unsqueeze(0).to(DEVICE), layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = comp_inputs.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * wm[name]).to(x.dtype), proj.bias)
                    recon_sum += nn.functional.mse_loss(pruned, dense).item() / len(linears)
        wanda_recon = recon_sum / ft_nsamples
        wanda_recon_per_layer.append(wanda_recon)

        # Target pattern indices (for supervised)
        target_idx = {}
        for name, mask in wm.items():
            mg = mask.view(-1, 4).cpu()
            target_idx[name] = wanda_mask_to_pattern_idx(mg, patterns_cpu).to(torch.int8)

        wanda_masks_all.append({n: v.bool().cpu() for n, v in wm.items()})
        if drop_norms_always:
            comp_norms_all.append({n: torch.zeros_like(v.cpu()) for n, v in cn.items()})
        else:
            comp_norms_all.append({n: v.cpu() for n, v in cn.items()})
        comp_hessian_all.append(hdiag)
        if use_weight_compensation:
            comp_weights_all.append(cw)
        else:
            comp_weights_all.append({})
        target_idx_all.append(target_idx)

        # Apply mask in-place and propagate (optionally with compensation)
        for name, proj in linears.items():
            with torch.no_grad():
                if compensated_propagation and name in cw:
                    proj.weight.data = cw[name].to(DEVICE, dtype=proj.weight.dtype)
                else:
                    proj.weight.data = (proj.weight.data.float() * wm[name]).to(proj.weight.dtype)
        for j in range(ncalib):
            with torch.no_grad():
                outs[j] = layer(
                    inps[j].unsqueeze(0).to(DEVICE),
                    **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
        inps, outs = outs, inps

        layers[li] = layer.cpu()
        del wm, cn, layer
        gc.collect(); torch.cuda.empty_cache()

        if li % 4 == 0 or li == num_layers - 1:
            print(f"[{(time.time()-t0):.0f}s]   propagated layer {li:2d}  "
                  f"wanda_recon={wanda_recon:.6f}")

    print(f"[{(time.time()-t0):.0f}s] Propagation complete. "
          f"Mean Wanda recon: {sum(wanda_recon_per_layer)/num_layers:.6f}")

    # --- Phase C: Save Wanda baseline model ---
    # For very large models (e.g. Llama-2-70B), orig_states + comp_weights_all
    # can consume 280+ GB of CPU RAM. save_pretrained also needs headroom to
    # pack and write shards. Offload both to /tmp before the save to avoid OOM,
    # then reload for Phase D (V5 training).
    _save_tmp_dir = None
    _orig_states_paths = None
    _comp_weights_paths = None
    _need_offload = (
        sum(p.numel() for p in model.parameters()) * 2 > 40 * (1024 ** 3)
    )  # model size > 40 GB in fp16 → offload (covers 30B+, keeps 7B/13B fast)
    if _need_offload:
        _save_tmp_dir = os.path.join(
            "/tmp", f"hyperprune_offload_{os.getpid()}")
        print(f"[{(time.time()-t0):.0f}s] Offloading orig_states and "
              f"comp_weights_all to {_save_tmp_dir} to free CPU RAM for save")
        _orig_states_paths = _offload_list_of_dicts_to_disk(
            orig_states, _save_tmp_dir, "orig_states")
        _comp_weights_paths = _offload_list_of_dicts_to_disk(
            comp_weights_all, _save_tmp_dir, "comp_weights")
        gc.collect()

    print(f"[{(time.time()-t0):.0f}s] Saving Wanda-pruned model to {wanda_dir}")
    _fix_generation_config(model)
    model.save_pretrained(wanda_dir)
    tokenizer.save_pretrained(wanda_dir)
    check_sparsity(model)

    if _need_offload:
        print(f"[{(time.time()-t0):.0f}s] Reloading offloaded CPU tensors")
        # Reload back into the original list objects so external references
        # (e.g. closures) see them. Lists were .clear()'d in place.
        for d in _reload_list_of_dicts_from_disk(_orig_states_paths):
            orig_states.append(d)
        for d in _reload_list_of_dicts_from_disk(_comp_weights_paths):
            comp_weights_all.append(d)
        try:
            os.rmdir(_save_tmp_dir)
        except OSError:
            pass
        gc.collect()

    # --- Phase D: Restore ORIGINAL weights for V5 training (layers stay on CPU) ---
    print(f"[{(time.time()-t0):.0f}s] Restoring original weights for V5 training")
    for li in range(num_layers):
        layers[li].load_state_dict(orig_states[li])

    # train_last_layer_only: re-apply Wanda hard masks to every layer except
    # the last pruned one, so propagating calibration inputs through the stack
    # produces the deployment-distribution input to the last layer. The
    # hypernet is then trained (supervised + LM-loss) ONLY on that last layer.
    if train_last_layer_only:
        last_pruned = num_layers - 1
        if skip_boundary_layers:
            last_pruned = num_layers - 2
        print(f"[{(time.time()-t0):.0f}s] train_last_layer_only=True → "
              f"re-applying Wanda hard masks to layers 0..{last_pruned - 1}, "
              f"training hypernet on L{last_pruned} only")
        with torch.no_grad():
            for li in range(last_pruned):
                if not wanda_masks_all[li]:
                    continue
                linears_li = get_llama_linears(layers[li])
                for name, proj in linears_li.items():
                    mask = wanda_masks_all[li][name].to(
                        proj.weight.device, dtype=proj.weight.dtype)
                    proj.weight.data = proj.weight.data * mask
        gc.collect(); torch.cuda.empty_cache()

    if cascade_passes > 1 or fresh_obs_compensation or enable_scalar_ft:
        _why = "multi-pass" if cascade_passes > 1 else ("fresh OBS" if fresh_obs_compensation else "scalar FT")
        print(f"[{(time.time()-t0):.0f}s] Keeping original states for "
              f"{_why} "
              f"(~{sum(sum(p.numel()*p.element_size() for p in s.values()) for s in orig_states)/1e9:.1f} GB CPU)")
    else:
        del orig_states
    gc.collect(); torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    total_gb = torch.cuda.mem_get_info()[1] / 1e9
    print(f"[{(time.time()-t0):.0f}s] Layers staying on CPU. GPU mem: "
          f"{total_gb - free_gb:.1f}/{total_gb:.1f} GB used")

    # --- Phase E: Build V5 hypernet(s) ---
    if hypernet_type == "cnn":
        hypernet_template = V5CNNHyperNet(
            num_layers=num_layers, channels=cnn_channels,
            kernel_size=cnn_kernel_size, emb_dim=emb_dim,
            use_layer_emb=use_layer_emb, use_comp_emb=use_comp_emb,
            use_row_pos=use_row_pos, use_hessian_diag=use_hessian_diag,
            use_saliency_scores=use_saliency_scores,
        ).to(DEVICE).float()
    elif hypernet_type == "cnn2d":
        hypernet_template = V5CNN2DHyperNet(
            num_layers=num_layers, channels=cnn2d_channels,
            kernel_size=cnn2d_kernel_size, emb_dim=emb_dim,
            use_layer_emb=use_layer_emb, use_comp_emb=use_comp_emb,
            use_row_pos=use_row_pos, use_hessian_diag=use_hessian_diag,
            use_saliency_scores=use_saliency_scores,
        ).to(DEVICE).float()
    else:
        hypernet_template = V5HyperNet(
            num_layers=num_layers, hidden_dim=hidden_dim, emb_dim=emb_dim,
            use_layer_emb=use_layer_emb, use_comp_emb=use_comp_emb,
            use_row_pos=use_row_pos, use_hessian_diag=use_hessian_diag,
            use_saliency_scores=use_saliency_scores,
        ).to(DEVICE).float()
    n_params_hyper = sum(p.numel() for p in hypernet_template.parameters())
    print(f"[{(time.time()-t0):.0f}s] V5 hypernet: type={hypernet_type} "
          f"use_layer_emb={use_layer_emb} "
          f"use_comp_emb={use_comp_emb}  params={n_params_hyper:,}  "
          f"per_layer={per_layer_hypernet}")

    if load_hypernet_path is not None and os.path.exists(load_hypernet_path):
        print(f"[{(time.time()-t0):.0f}s] Loading hypernet from {load_hypernet_path}")
        hypernet_template.load_state_dict(
            torch.load(load_hypernet_path, map_location=DEVICE, weights_only=True))
        skip_supervised = True
        print(f"[{(time.time()-t0):.0f}s] Hypernet loaded; skipping supervised pretrain")

    if per_layer_hypernet:
        # Global supervised pretraining runs FIRST (same as shared),
        # then per-layer FT forks from the pretrained state.
        print(f"[{(time.time()-t0):.0f}s] Per-layer hypernet mode: global supervised "
              f"pretraining ({sup_steps} steps) then per-layer FT")
        hypernet = hypernet_template
    else:
        # --- Global supervised pretrain (shared hypernet) ---
        hypernet = hypernet_template

    if skip_supervised:
        print(f"[{(time.time()-t0):.0f}s] skip_supervised=True → bypassing "
              f"supervised pretraining; hypernet starts from random init")
        last_acc = 0.0
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        total_gb = torch.cuda.mem_get_info()[1] / 1e9
        print(f"[{(time.time()-t0):.0f}s] GPU mem after (skipped) supervised: "
              f"{total_gb - free_gb:.1f}/{total_gb:.1f} GB used")
    else:
        if use_real_hessian and comp_hessian_all:
            hypernet._real_hessian_all = comp_hessian_all
        else:
            hypernet._real_hessian_all = None
        hypernet._real_hessian = None
        print(f"[{(time.time()-t0):.0f}s] Supervised pretraining: {sup_steps} steps lr={sup_lr}")
        if sup_fixed_rows and fixed_rows_count > 0:
            print(f"[{(time.time()-t0):.0f}s]   sup_fixed_rows=True → Stage A samples only "
                  f"rows [{'0' if fixed_rows_pos == 'first' else '(out_dim - ' + str(fixed_rows_count) + ')'}, "
                  f"{'+' if fixed_rows_pos == 'first' else ''}{fixed_rows_count}) per component")
        optimizer = torch.optim.AdamW(hypernet.parameters(), lr=sup_lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sup_steps)

        # Supervised task universe: (layer_idx, comp_name, comp_idx).
        # Boundary layers (when skip_boundary_layers=True) have empty target_idx
        # and are naturally excluded by the loop below.
        sup_tasks = []
        sup_range = range(num_layers)
        if train_last_layer_only:
            last_pruned = num_layers - 1
            if skip_boundary_layers:
                last_pruned = num_layers - 2
            sup_range = [last_pruned]
        for li in sup_range:
            for name in target_idx_all[li]:
                sup_tasks.append((li, name, COMP_MAP[name]))
        print(f"[{(time.time()-t0):.0f}s] Supervised task universe: {len(sup_tasks)} "
              f"(layer, comp) tasks")

        BATCH_GROUPS = 50_000

        def eval_sup_acc():
            correct, total = 0, 0
            sample = random.sample(sup_tasks, min(48, len(sup_tasks)))
            with torch.no_grad():
                for (li, name, ci) in sample:
                    if hasattr(hypernet, '_real_hessian_all') and hypernet._real_hessian_all:
                        hypernet._real_hessian = hypernet._real_hessian_all[li].get(name)
                    else:
                        hypernet._real_hessian = None
                    proj = get_llama_linears(layers[li])[name]
                    w = proj.weight.data.to(DEVICE).float()
                    out_dim, in_dim = w.shape
                    gpr = in_dim // 4
                    w_g = weight_to_groups(w)
                    tgt = target_idx_all[li][name].long().to(DEVICE)
                    norms = comp_norms_all[li][name].to(DEVICE)
                    inp_ng = make_grouped_norms(norms, out_dim)
                    # Restrict eval to the same fixed slice Stage A trained on.
                    if sup_fixed_rows and fixed_rows_count > 0:
                        R = min(fixed_rows_count, out_dim)
                        rs_fix = 0 if fixed_rows_pos == "first" else (out_dim - R)
                        s0 = rs_fix * gpr
                        e0 = (rs_fix + R) * gpr
                    else:
                        s0, e0 = 0, w_g.shape[0]
                    _eval_chunk = (BATCH_GROUPS // gpr) * gpr if hypernet_type in ("cnn", "cnn2d") else BATCH_GROUPS
                    if _eval_chunk == 0:
                        _eval_chunk = gpr
                    for s in range(s0, e0, _eval_chunk):
                        e = min(s + _eval_chunk, e0)
                        ef = _extra_feats(
                            hypernet, w_g[s:e], inp_ng[s:e],
                            torch.arange(s, e, device=DEVICE), gpr, out_dim)
                        lo = hypernet.get_logits(w_g[s:e], li, ci,
                                                  inp_norms_group=inp_ng[s:e], **ef)
                        correct += (lo.argmax(-1) == tgt[s:e]).sum().item()
                        total += e - s
                    del w, w_g, tgt, norms, inp_ng
            torch.cuda.empty_cache()
            return correct / total if total else 0.0

        last_acc = 0.0
        for step in range(sup_steps):
            li, name, ci = random.choice(sup_tasks)
            proj = get_llama_linears(layers[li])[name]
            w_cpu = proj.weight.data            # fp16 on CPU
            out_dim = w_cpu.shape[0]
            in_dim = w_cpu.shape[1]
            groups_per_row = in_dim // 4
            N = w_cpu.numel() // 4
            # Optionally restrict sampling to the fixed row slice that
            # Stage B will use. Groups for rows [rs, re) correspond to the
            # flat index range [rs*groups_per_row, re*groups_per_row).
            if sup_fixed_rows and fixed_rows_count > 0:
                R = min(fixed_rows_count, out_dim)
                rs_fix = 0 if fixed_rows_pos == "first" else (out_dim - R)
                lo_g = rs_fix * groups_per_row
                hi_g = (rs_fix + R) * groups_per_row
            else:
                lo_g = 0
                hi_g = N
            pool = hi_g - lo_g
            batch = min(BATCH_GROUPS, pool)

            w_g_cpu = w_cpu.view(-1, 4)
            norms_g_cpu = comp_norms_all[li][name].view(-1, 4)

            if hypernet_type == "cnn":
                lo_row = lo_g // groups_per_row
                hi_row = hi_g // groups_per_row
                B_rows = max(1, min(BATCH_GROUPS // groups_per_row, hi_row - lo_row))
                row_indices = torch.randint(lo_row, hi_row, (B_rows,))
                idx_cpu = torch.cat([
                    torch.arange(r * groups_per_row, (r + 1) * groups_per_row)
                    for r in row_indices.sort()[0]
                ])
                batch = idx_cpu.shape[0]
            elif hypernet_type == "cnn2d":
                # 2D conv requires CONTIGUOUS rows so the row-neighborhood
                # matches real adjacency in the weight matrix.
                lo_row = lo_g // groups_per_row
                hi_row = hi_g // groups_per_row
                B_rows = max(1, min(BATCH_GROUPS // groups_per_row, hi_row - lo_row))
                max_rs = hi_row - B_rows
                rs_row = random.randint(lo_row, max_rs) if max_rs > lo_row else lo_row
                idx_cpu = torch.arange(rs_row * groups_per_row,
                                        (rs_row + B_rows) * groups_per_row)
                batch = idx_cpu.shape[0]
            else:
                idx_cpu = torch.randint(lo_g, hi_g, (batch,))

            w_g_batch = w_g_cpu[idx_cpu].to(DEVICE, non_blocking=True).float()
            norms_batch = norms_g_cpu[idx_cpu % groups_per_row].to(
                DEVICE, non_blocking=True)

            tgt_batch = target_idx_all[li][name][idx_cpu].long().to(
                DEVICE, non_blocking=True)

            # Extra features for this random batch
            if hasattr(hypernet, '_real_hessian_all') and hypernet._real_hessian_all:
                hypernet._real_hessian = hypernet._real_hessian_all[li].get(name)
            else:
                hypernet._real_hessian = None
            ef = _extra_feats(
                hypernet, w_g_batch, norms_batch,
                idx_cpu.to(DEVICE).float(), groups_per_row, out_dim)

            optimizer.zero_grad()
            logits = hypernet.get_logits(
                w_g_batch, li, ci, inp_norms_group=norms_batch, **ef)
            loss = F.cross_entropy(logits, tgt_batch)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % max(1, sup_steps // 10) == 0 or step == sup_steps - 1:
                last_acc = eval_sup_acc()
                print(f"[{(time.time()-t0):.0f}s]   sup step {step:5d}  "
                      f"loss={loss.item():.4f}  acc~{last_acc:.4f}")

        print(f"[{(time.time()-t0):.0f}s] Supervised done. sup_acc~{last_acc:.4f}")
        del optimizer, scheduler
        gc.collect(); torch.cuda.empty_cache()
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        total_gb = torch.cuda.mem_get_info()[1] / 1e9
        print(f"[{(time.time()-t0):.0f}s] GPU mem after supervised: "
              f"{total_gb - free_gb:.1f}/{total_gb:.1f} GB used")

    # ---------------------------------------------------------------
    # train_last_layer_only branch: skip cascade entirely, run LM-loss FT
    # on the last pruned layer only. Layers 0..last_pruned-1 are already
    # Wanda-masked (done after weight restore), so propagating the fresh
    # inputs through them naturally produces the deployment-distribution
    # inputs at the last layer.
    # ---------------------------------------------------------------
    if train_last_layer_only:
        last_pruned = num_layers - 1
        if skip_boundary_layers:
            last_pruned = num_layers - 2
        print(f"[{(time.time()-t0):.0f}s] train_last_layer_only branch: "
              f"propagating fresh inputs through Wanda-masked L0..L{last_pruned - 1}")

        # Rolling propagate of fresh layer-0 inputs through the now Wanda-
        # masked layers 0..last_pruned-1. Result: `inps` at L{last_pruned}.
        inps_ll = inps_for_cascade.clone() if inps_for_cascade is not None else None
        if inps_ll is None:
            raise RuntimeError("train_last_layer_only requires ft_mode=cascade "
                               "so that fresh layer-0 inputs were saved.")
        outs_ll = torch.zeros_like(inps_ll)
        for li in range(last_pruned):
            layer = layers[li].to(DEVICE)
            for j in range(ncalib):
                with torch.no_grad():
                    outs_ll[j] = layer(
                        inps_ll[j].unsqueeze(0).to(DEVICE),
                        **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
            inps_ll, outs_ll = outs_ll, inps_ll
            layers[li] = layer.cpu()
            del layer
            gc.collect(); torch.cuda.empty_cache()
        del outs_ll
        gc.collect(); torch.cuda.empty_cache()

        # Now train the hypernet on the last layer via LM-loss.
        optimizer_ft = torch.optim.AdamW(
            hypernet.parameters(), lr=ft_lr, weight_decay=0.01)

        last_layer = layers[last_pruned].to(DEVICE)
        last_linears = get_llama_linears(last_layer)
        comp_norms_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[last_pruned].items()}

        lm_ft_nsamples = min(4, ft_nsamples)
        lm_rows = rows_per_step
        print(f"[{(time.time()-t0):.0f}s] LM-loss FT on L{last_pruned} "
              f"(inner_steps={last_layer_lm_inner_steps}, rows={lm_rows}, "
              f"nsamples={lm_ft_nsamples})")
        torch.cuda.reset_peak_memory_stats()
        ft_t_start = time.time()
        avg_lm = _last_layer_lm_loss_inner(
            last_layer, last_pruned, hypernet, optimizer_ft,
            inps_ll[:lm_ft_nsamples], calib_token_ids, layer_kwargs,
            comp_norms_gpu, model.model.norm, model.lm_head,
            last_layer_lm_inner_steps, lm_rows, tau,
            drop_norms_in_ft=drop_norms_in_ft,
            seq_chunks=lm_loss_seq_chunks)
        ft_wall = time.time() - ft_t_start
        ft_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[{(time.time()-t0):.0f}s] L{last_pruned}: LM avg loss = {avg_lm:.4f} "
              f"wall={ft_wall:.1f}s  peak GPU={ft_peak_gb:.2f} GB")

        # Hard mask for the last layer (with residual bias if enabled)
        patterns_gpu = hypernet.patterns
        pred_masks_last = {}
        with torch.no_grad():
            for name, proj in last_linears.items():
                w = proj.weight.data.float()
                out_dim_e, in_dim_e = w.shape
                gpr_e = in_dim_e // 4
                w_g = weight_to_groups(w)
                inp_ng_full = make_grouped_norms(comp_norms_gpu[name], out_dim_e)
                if drop_norms_in_ft:
                    inp_ng_full = torch.zeros_like(inp_ng_full)
                wanda_pb = None
                if wanda_residual_alpha > 0 and name in target_idx_all[last_pruned]:
                    wi = target_idx_all[last_pruned][name].long().to(w_g.device)
                    wanda_pb = wanda_residual_alpha * F.one_hot(wi, 6).float()
                all_idx = []
                for s in range(0, w_g.shape[0], 50000):
                    e = min(s + 50000, w_g.shape[0])
                    ef = _extra_feats(
                        hypernet, w_g[s:e], inp_ng_full[s:e],
                        torch.arange(s, e, device=w_g.device), gpr_e, out_dim_e)
                    pb = wanda_pb[s:e] if wanda_pb is not None else None
                    lo = hypernet.get_logits(
                        w_g[s:e], last_pruned, COMP_MAP[name],
                        inp_norms_group=inp_ng_full[s:e], prior_bias=pb, **ef)
                    all_idx.append(lo.argmax(-1))
                idx = torch.cat(all_idx, 0)
                pred_masks_last[name] = patterns_gpu[idx].view(w.shape)

            for name, proj in last_linears.items():
                proj.weight.data = (
                    proj.weight.data.float() * pred_masks_last[name]).to(
                    proj.weight.dtype)

        layers[last_pruned] = last_layer.cpu()
        del last_layer, last_linears, pred_masks_last, comp_norms_gpu
        gc.collect(); torch.cuda.empty_cache()

        print(f"[{(time.time()-t0):.0f}s] Saving model to {save_dir}")
        _fix_generation_config(model)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        torch.save(hypernet.state_dict(), os.path.join(save_dir, "v5_hypernet.pth"))
        check_sparsity(model)

        summary = {
            "config": cfg,
            "num_layers": num_layers,
            "variant": "train_last_layer_only",
            "last_pruned_layer": last_pruned,
            "last_layer_lm_inner_steps": last_layer_lm_inner_steps,
            "last_layer_lm_avg_loss": avg_lm,
            "ft_wall_s": ft_wall,
            "ft_peak_gb": ft_peak_gb,
            "sup_acc_final": last_acc,
            "hypernet_params": n_params_hyper,
            "total_time_s": time.time() - t0,
        }
        with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"[{(time.time()-t0):.0f}s] Training summary saved. TOTAL TIME: "
              f"{(time.time()-t0)/60:.1f} min")
        return

    # ---------------------------------------------------------------
    # FT branch: cascade-consistent or joint
    # ---------------------------------------------------------------
    if ft_mode == "cascade":
        print(f"[{(time.time()-t0):.0f}s] FT mode: CASCADE-CONSISTENT (sequential)")
        print(f"[{(time.time()-t0):.0f}s]   per_layer_hypernet={per_layer_hypernet}, "
              f"block_size={block_size}, "
              f"inner_steps_per_layer={cascade_inner_steps}, "
              f"lr={ft_lr}, prior_transfer={prior_transfer}, "
              f"skip_boundary_layers={skip_boundary_layers}, "
              f"last_layer_lm_loss={last_layer_lm_loss}, "
              f"drop_norms_in_ft={drop_norms_in_ft}")
        if prior_transfer:
            print(f"[{(time.time()-t0):.0f}s]   prior schedule: gamma0={prior_gamma0} "
                  f"alpha={prior_alpha} beta={prior_beta}")
        if last_layer_lm_loss:
            print(f"[{(time.time()-t0):.0f}s]   last-K-layer LM loss enabled, "
                  f"K={lm_loss_last_k_layers}, inner_steps={last_layer_lm_inner_steps}, "
                  f"seq_chunks={lm_loss_seq_chunks}")
        if fixed_rows_count > 0:
            print(f"[{(time.time()-t0):.0f}s]   fixed-rows hypernet enabled, "
                  f"count={fixed_rows_count}, pos={fixed_rows_pos} "
                  f"(non-trained rows reuse Wanda hard mask)")
        if per_component_hypernet:
            # Per-component hypernet: each of 32×7 components gets its own
            # copy. Processes one component at a time → large row coverage.
            pretrained_state = copy.deepcopy(hypernet.state_dict())
            print(f"[{(time.time()-t0):.0f}s] Per-component mode: "
                  f"per_comp_sup_steps={per_comp_sup_steps}")
            v5_recon_per_layer, prior_recon_cascade, agree_per_layer = \
                cascade_ft_percomp(
                    layers, num_layers, hypernet_template,
                    inps_for_cascade, layer_kwargs, ncalib, ft_nsamples,
                    comp_norms_all, target_idx_all,
                    cascade_inner_steps, tau, t0,
                    sup_lr=sup_lr, ft_lr=ft_lr,
                    pretrained_state=pretrained_state,
                    per_comp_sup_steps=per_comp_sup_steps,
                    wanda_residual_alpha=wanda_residual_alpha,
                    last_layer_lm_loss=last_layer_lm_loss,
                    last_layer_lm_inner_steps=last_layer_lm_inner_steps,
                    lm_loss_last_k_layers=lm_loss_last_k_layers,
                    lm_from_layer=lm_from_layer,
                    calib_token_ids=calib_token_ids,
                    model_norm=model.model.norm,
                    model_lm_head=model.lm_head)
            del inps_for_cascade
            gc.collect(); torch.cuda.empty_cache()

            print(f"[{(time.time()-t0):.0f}s] Per-component cascade done. "
                  f"Saving model to {save_dir}")
            _fix_generation_config(model)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            check_sparsity(model)

            summary = {
                "config": cfg,
                "num_layers": num_layers,
                "ft_mode": "cascade",
                "per_component_hypernet": True,
                "per_comp_sup_steps": per_comp_sup_steps,
                "cascade_inner_steps": cascade_inner_steps,
                "prior_recon_per_layer": prior_recon_cascade,
                "v5_recon_per_layer": v5_recon_per_layer,
                "mask_agreement_per_layer": agree_per_layer,
                "prior_mean_recon": sum(prior_recon_cascade) / num_layers,
                "v5_mean_recon": sum(v5_recon_per_layer) / num_layers,
                "sup_acc_final": last_acc,
                "hypernet_params": n_params_hyper,
                "total_time_s": time.time() - t0,
            }
            with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
                json.dump(summary, f, indent=2, default=str)
            print(f"[{(time.time()-t0):.0f}s] Training summary saved. "
                  f"TOTAL TIME: {(time.time()-t0)/60:.1f} min")
            return

        elif per_layer_hypernet:
            # Per-layer hypernet mode: each layer gets its OWN copy of the
            # hypernet. In normal mode each layer forks from the globally-
            # supervised state (`pretrained_state`). When skip_supervised
            # is set, we pass None so the per-layer loop warm-starts each
            # layer from the previous layer's trained state instead.
            if skip_supervised:
                pretrained_state_pl = None
            else:
                pretrained_state_pl = copy.deepcopy(hypernet.state_dict())
            # When skip_supervised, also skip the per-layer Wanda-imitation
            # pretraining stage (it depends on activation norms).
            pl_sup_steps = 0 if skip_supervised else per_layer_sup_steps
            v5_recon_per_layer, prior_recon_cascade, agree_per_layer = \
                cascade_ft_perlayer(
                    layers, num_layers, hypernet_template,
                    inps_for_cascade, layer_kwargs, ncalib, ft_nsamples,
                    comp_norms_all, target_idx_all,
                    cascade_inner_steps, rows_per_step, tau, t0,
                    per_layer_sup_steps=pl_sup_steps,
                    sup_lr=sup_lr, ft_lr=ft_lr,
                    last_layer_lm_loss=last_layer_lm_loss,
                    last_layer_lm_inner_steps=last_layer_lm_inner_steps,
                    lm_loss_last_k_layers=lm_loss_last_k_layers,
                    calib_token_ids=calib_token_ids,
                    model_norm=model.model.norm,
                    model_lm_head=model.lm_head,
                    pretrained_state=pretrained_state_pl,
                    drop_norms_in_ft=drop_norms_in_ft,
                    wanda_residual_alpha=wanda_residual_alpha)
            del inps_for_cascade
            gc.collect(); torch.cuda.empty_cache()

            # Save + summary
            print(f"[{(time.time()-t0):.0f}s] Per-layer cascade done. "
                  f"Saving model to {save_dir}")
            _fix_generation_config(model)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            check_sparsity(model)

            summary = {
                "config": cfg,
                "num_layers": num_layers,
                "ft_mode": "cascade",
                "per_layer_hypernet": True,
                "per_layer_sup_steps": per_layer_sup_steps,
                "cascade_inner_steps": cascade_inner_steps,
                "prior_recon_per_layer": prior_recon_cascade,
                "v5_recon_per_layer": v5_recon_per_layer,
                "mask_agreement_per_layer": agree_per_layer,
                "prior_mean_recon": sum(prior_recon_cascade) / num_layers,
                "v5_mean_recon": sum(v5_recon_per_layer) / num_layers,
                "sup_acc_final": 0.0,  # not applicable for per-layer mode
                "hypernet_params": n_params_hyper,
                "total_time_s": time.time() - t0,
            }
            with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
                json.dump(summary, f, indent=2, default=str)
            print(f"[{(time.time()-t0):.0f}s] Training summary saved. "
                  f"TOTAL TIME: {(time.time()-t0)/60:.1f} min")
            return

        # --- Shared hypernet path (existing) ---
        optimizer_ft = torch.optim.AdamW(
            hypernet.parameters(), lr=ft_lr, weight_decay=0.01)

        # Store real Hessian data on hypernet for use by _extra_feats
        if use_real_hessian and comp_hessian_all:
            hypernet._real_hessian_all = comp_hessian_all
        else:
            hypernet._real_hessian_all = None
        hypernet._real_hessian = None

        # Save cascade inputs for fresh OBS compensation later
        if fresh_obs_compensation:
            inps_cascade_for_obs = inps_for_cascade.clone()
        # Save cascade inputs for scalar FT later
        if enable_scalar_ft:
            inps_cascade_for_scalar = inps_for_cascade.clone()

        # Measure peak GPU and wall-time across the whole cascade FT phase.
        torch.cuda.reset_peak_memory_stats()
        cascade_t_start = time.time()

        for pass_idx in range(cascade_passes):
            if pass_idx > 0:
                # Restore original weights for the next pass.
                # The hypernet + optimizer state carry over (warm start).
                print(f"[{(time.time()-t0):.0f}s] ---- Cascade pass "
                      f"{pass_idx+1}/{cascade_passes}: restoring original "
                      f"weights and re-sweeping ----")
                for li in range(num_layers):
                    layers[li].load_state_dict(orig_states[li])

            if block_size > 1:
                v5_recon_per_layer, prior_recon_cascade, agree_per_layer = \
                    cascade_consistent_block_ft(
                        layers, num_layers, hypernet, optimizer_ft,
                        inps_for_cascade, layer_kwargs, ncalib, ft_nsamples,
                        comp_norms_all, block_inner_steps, rows_per_step, tau, t0,
                        block_size=block_size,
                        final_block_lm_loss=last_layer_lm_loss,
                        drop_norms_in_ft=drop_norms_in_ft,
                        calib_token_ids=calib_token_ids,
                        model_norm=model.model.norm,
                        model_lm_head=model.lm_head,
                        hypernet_type=hypernet_type,
                        deploy_both_ends=deploy_both_ends)
            else:
                v5_recon_per_layer, prior_recon_cascade, agree_per_layer = \
                    cascade_consistent_ft(
                        layers, num_layers, hypernet, optimizer_ft,
                        inps_for_cascade, layer_kwargs, ncalib, ft_nsamples,
                        comp_norms_all, cascade_inner_steps, rows_per_step, tau, t0,
                        prior_transfer=prior_transfer,
                        prior_gamma0=prior_gamma0, prior_alpha=prior_alpha,
                        prior_beta=prior_beta,
                        skip_boundary_layers=skip_boundary_layers,
                        last_layer_lm_loss=last_layer_lm_loss,
                        last_layer_lm_inner_steps=last_layer_lm_inner_steps,
                        lm_loss_last_k_layers=lm_loss_last_k_layers,
                        dense_layer_indices=boundary_set if boundary_set else None,
                        drop_norms_in_ft=drop_norms_in_ft,
                        wanda_residual_alpha=wanda_residual_alpha,
                        target_idx_all=target_idx_all,
                        lm_memory_mode=lm_memory_mode,
                        lm_loss_seq_chunks=lm_loss_seq_chunks,
                        fixed_rows_count=fixed_rows_count,
                        fixed_rows_pos=fixed_rows_pos,
                        wanda_masks_all=wanda_masks_all,
                        calib_token_ids=calib_token_ids,
                        model_norm=model.model.norm,
                        model_lm_head=model.lm_head,
                        hypernet_type=hypernet_type,
                        deploy_both_ends=deploy_both_ends,
                        comp_weights_all=comp_weights_all if use_weight_compensation else None,
                        per_layer_alpha=per_layer_alpha,
                        alpha_schedule=alpha_schedule,
                        train_on_compensated=train_on_compensated)
            print(f"[{(time.time()-t0):.0f}s] Cascade pass {pass_idx+1}/"
                  f"{cascade_passes} done. v5_mean_recon="
                  f"{sum(v5_recon_per_layer)/num_layers:.6f}")

        cascade_wall = time.time() - cascade_t_start
        cascade_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[{(time.time()-t0):.0f}s] Cascade FT wall-time = "
              f"{cascade_wall:.1f} s  peak GPU = {cascade_peak_gb:.2f} GB")

        if cascade_passes > 1:
            del orig_states
        del optimizer_ft, inps_for_cascade
        gc.collect(); torch.cuda.empty_cache()

        # Fresh OBS compensation: re-compute weight compensation for
        # the hypernet's final masks using the Hessian.
        if fresh_obs_compensation and prior_source == "sparsegpt":
            print(f"[{(time.time()-t0):.0f}s] Computing fresh OBS compensation "
                  f"for hypernet masks ({num_layers} layers)")
            inps_obs = inps_cascade_for_obs if 'inps_cascade_for_obs' in dir() else None
            if inps_obs is None:
                print("WARNING: No cached inputs for fresh OBS; skipping")
                fresh_obs_compensation = False
            if fresh_obs_compensation:
                obs_outs = torch.zeros_like(inps_obs)
                for li in range(num_layers):
                    layer = layers[li].to(DEVICE)
                    linears_l = get_llama_linears(layer)
                    v5_mask = {n: (p.weight.data != 0).float()
                               for n, p in linears_l.items()}
                    layers[li].load_state_dict(orig_states[li])
                    layer = layers[li].to(DEVICE)
                    linears_l = get_llama_linears(layer)
                    # Collect Hessian via forward hooks
                    H_dict = {}
                    nsamples_count = {}
                    for name, proj in linears_l.items():
                        H_dict[name] = torch.zeros(
                            proj.weight.shape[1], proj.weight.shape[1],
                            device=DEVICE, dtype=torch.float32)
                        nsamples_count[name] = 0
                    handles = []
                    for name, proj in linears_l.items():
                        def make_hook(nm):
                            def hook(_, inp, out):
                                x = inp[0].data.float()
                                if x.dim() == 3:
                                    x = x.reshape(-1, x.shape[-1])
                                H_dict[nm] += x.t().matmul(x)
                                nsamples_count[nm] += x.shape[0]
                            return hook
                        handles.append(proj.register_forward_hook(make_hook(name)))
                    with torch.no_grad():
                        for j in range(ncalib):
                            layer(inps_obs[j].unsqueeze(0).to(DEVICE),
                                  **kwargs_to_device(layer_kwargs, DEVICE))
                    for h in handles:
                        h.remove()
                    # Apply OBS compensation with hypernet masks
                    for name, proj in linears_l.items():
                        H = H_dict[name] / nsamples_count[name]
                        prune_mask = (~v5_mask[name].bool()).to(DEVICE)
                        w_orig = proj.weight.data.float().to(DEVICE)
                        w_comp = obs_compensate(w_orig, prune_mask, H)
                        proj.weight.data = w_comp.to(proj.weight.dtype)
                        del H
                    del H_dict
                    # Propagate through compensated layer
                    for j in range(ncalib):
                        with torch.no_grad():
                            obs_outs[j] = layer(
                                inps_obs[j].unsqueeze(0).to(DEVICE),
                                **kwargs_to_device(layer_kwargs, DEVICE))[0].cpu()
                    inps_obs, obs_outs = obs_outs, inps_obs
                    layers[li] = layer.cpu()
                    del v5_mask
                    gc.collect(); torch.cuda.empty_cache()
                    if li % 8 == 0 or li == num_layers - 1:
                        print(f"[{(time.time()-t0):.0f}s]   OBS compensation layer {li}")
                del inps_obs, obs_outs
                if not enable_scalar_ft:
                    del orig_states
                if 'inps_cascade_for_obs' in dir():
                    del inps_cascade_for_obs
                gc.collect(); torch.cuda.empty_cache()
                print(f"[{(time.time()-t0):.0f}s] Fresh OBS compensation done")

        # Group-wise learnable scalar finetune on top of the final pruned
        # (and optionally fresh-OBS-compensated) weights. Keeps 2:4 exactly.
        if enable_scalar_ft:
            print(f"[{(time.time()-t0):.0f}s] Running scalar FT "
                  f"({scalar_ft_steps} steps/layer, lr={scalar_ft_lr})")
            torch.cuda.reset_peak_memory_stats()
            sft_t = time.time()
            inps_scalar = inps_cascade_for_scalar if 'inps_cascade_for_scalar' in dir() else None
            if inps_scalar is None:
                print("WARNING: No cached inputs for scalar FT; skipping")
            else:
                scalar_ft_pass(
                    layers, num_layers, orig_states, inps_scalar,
                    layer_kwargs, ncalib, ft_nsamples,
                    scalar_ft_steps, scalar_ft_lr, DEVICE, t0,
                    boundary_set=boundary_set, m=4)
                print(f"[{(time.time()-t0):.0f}s] Scalar FT done "
                      f"wall={time.time()-sft_t:.1f}s  "
                      f"peak GPU = {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
                del inps_scalar, orig_states
                if 'inps_cascade_for_scalar' in dir():
                    del inps_cascade_for_scalar
                gc.collect(); torch.cuda.empty_cache()

        # Cascade FT already applied hard masks in place + did per-layer eval.
        # Free disk by deleting the prior ref model before saving the final
        # model. Skip when output.preserve_wanda_dir is set — needed when the
        # wanda_dir checkpoint itself is a baseline we want to evaluate later.
        preserve_wanda_dir = bool(cfg.get("output", {}).get("preserve_wanda_dir", False))
        if save_dir != wanda_dir and not preserve_wanda_dir:
            ref_files = glob.glob(os.path.join(wanda_dir, "model*.safetensors"))
            for f in ref_files:
                os.remove(f)
                print(f"[{(time.time()-t0):.0f}s] Freed disk: removed {f}")
            idx_f = os.path.join(wanda_dir, "model.safetensors.index.json")
            if os.path.exists(idx_f):
                os.remove(idx_f)
        elif preserve_wanda_dir and save_dir != wanda_dir:
            print(f"[{(time.time()-t0):.0f}s] preserve_wanda_dir=True → "
                  f"keeping {wanda_dir}/model*.safetensors")
        # cascade_consistent_ft has already written hard masks into model.
        # comp_weights_all is no longer needed — free it so large models
        # (70B) don't OOM during save_pretrained's shard packing.
        if comp_weights_all:
            comp_weights_all.clear()
        gc.collect()
        print(f"[{(time.time()-t0):.0f}s] Cascade-FT done. Saving model to {save_dir}")
        _fix_generation_config(model)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        torch.save(hypernet.state_dict(), os.path.join(save_dir, "v5_hypernet.pth"))
        check_sparsity(model)

        summary = {
            "config": cfg,
            "num_layers": num_layers,
            "ft_mode": "cascade",
            "prior_source": prior_source,
            "prior_transfer": prior_transfer,
            "prior_gamma0": prior_gamma0,
            "prior_alpha": prior_alpha,
            "prior_beta": prior_beta,
            "skip_boundary_layers": skip_boundary_layers,
            "last_layer_lm_loss": last_layer_lm_loss,
            "lm_loss_last_k_layers": lm_loss_last_k_layers,
            "last_layer_lm_inner_steps": last_layer_lm_inner_steps,
            "cascade_inner_steps": cascade_inner_steps,
            "block_size": block_size,
            "block_inner_steps": block_inner_steps,
            "drop_norms_in_ft": drop_norms_in_ft,
            "cascade_passes": cascade_passes,
            "prior_recon_per_layer": prior_recon_cascade,  # cascade-time wanda local
            "wanda_recon_per_layer_initial": wanda_recon_per_layer,  # original wanda cascade
            "v5_recon_per_layer": v5_recon_per_layer,
            "mask_agreement_per_layer": agree_per_layer,
            "prior_mean_recon_cascade": sum(prior_recon_cascade) / num_layers,
            "wanda_mean_recon_initial": sum(wanda_recon_per_layer) / num_layers,
            "v5_mean_recon": sum(v5_recon_per_layer) / num_layers,
            "sup_acc_final": last_acc,
            "hypernet_params": n_params_hyper,
            "total_time_s": time.time() - t0,
        }
        with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"[{(time.time()-t0):.0f}s] Training summary saved. TOTAL TIME: "
              f"{(time.time()-t0)/60:.1f} min")
        return

    # --- Phase F (joint): Reconstruction fine-tuning (per-layer visits) ---
    loss_weights = compute_loss_weights(
        loss_weighting, wanda_recon_per_layer, num_layers, exp_decay_tau)
    fts_layers = [li for li in range(num_layers) if li >= freeze_layers_below]
    print(f"[{(time.time()-t0):.0f}s] FT: {ft_passes} passes × "
          f"{len(fts_layers)} layers × {ft_inner_steps} inner steps  "
          f"(lr={ft_lr}, weighting={loss_weighting}, "
          f"freeze<{freeze_layers_below})")
    print(f"[{(time.time()-t0):.0f}s]   loss_weights[0..7]   = "
          f"{[round(x,3) for x in loss_weights[:8]]}")
    print(f"[{(time.time()-t0):.0f}s]   loss_weights[24..31] = "
          f"{[round(x,3) for x in loss_weights[24:]]}")
    optimizer_ft = torch.optim.AdamW(hypernet.parameters(), lr=ft_lr, weight_decay=0.01)
    ft_stats = []

    if not fts_layers:
        print(f"[{(time.time()-t0):.0f}s] WARNING: all layers frozen, skipping FT")

    for outer in range(ft_passes):
        layer_order = fts_layers.copy()
        random.shuffle(layer_order)
        for li in layer_order:
            layer = layers[li].to(DEVICE)              # ~25 ms
            linears = get_llama_linears(layer)
            avg_loss = layer_visit_ft(
                hypernet, optimizer_ft, layer, li, linears,
                inps_per_layer[li], layer_kwargs,
                comp_norms_all[li],                     # CPU dict
                ft_nsamples, ft_inner_steps, rows_per_step,
                tau, num_layers,
                loss_weight=loss_weights[li])
            ft_stats.append({"pass": outer, "layer": li, "avg_loss": avg_loss})
            layers[li] = layer.cpu()                    # offload
            del linears, layer
            gc.collect(); torch.cuda.empty_cache()
        n_visited = len(layer_order)
        if n_visited > 0:
            print(f"[{(time.time()-t0):.0f}s]   FT pass {outer+1}/{ft_passes} done  "
                  f"(mean loss this pass={sum(s['avg_loss'] for s in ft_stats[-n_visited:])/n_visited:.6f})")

    del optimizer_ft

    # --- Phase G: Evaluate per-layer V5 recon loss before applying masks ---
    print(f"[{(time.time()-t0):.0f}s] Evaluating per-layer V5 recon loss")
    v5_recon_per_layer = []
    agree_per_layer = []
    with torch.no_grad():
        for li in range(num_layers):
            layer = layers[li].to(DEVICE)
            linears = get_llama_linears(layer)
            comp_norms_li_gpu = {n: v.to(DEVICE) for n, v in comp_norms_all[li].items()}
            pred_masks = {}
            agree_total, agree_count = 0, 0
            for name, proj in linears.items():
                w = proj.weight.data.float()
                w_g = weight_to_groups(w)
                inp_ng = make_grouped_norms(comp_norms_li_gpu[name], w.shape[0])
                all_idx = []
                for s in range(0, w_g.shape[0], 50000):
                    e = min(s + 50000, w_g.shape[0])
                    lo = hypernet.get_logits(
                        w_g[s:e], li, COMP_MAP[name], inp_norms_group=inp_ng[s:e])
                    all_idx.append(lo.argmax(-1))
                idx = torch.cat(all_idx, 0)
                mask = hypernet.patterns[idx].view(w.shape)
                pred_masks[name] = mask
                tgt = target_idx_all[li][name].long().to(DEVICE)
                agree_total += (idx == tgt).sum().item()
                agree_count += idx.numel()
                del tgt

            recon = 0.0
            for j in range(ft_nsamples):
                comp_inputs, _ = collect_component_inputs(
                    layer, inps_per_layer[li][j].unsqueeze(0).to(DEVICE),
                    layer_kwargs, DEVICE)
                for name, proj in linears.items():
                    w = proj.weight.detach().float()
                    x = comp_inputs.pop(name).float()
                    dense = nn.functional.linear(x, w, proj.bias)
                    pruned = nn.functional.linear(
                        x, (w * pred_masks[name]).to(x.dtype), proj.bias)
                    recon += nn.functional.mse_loss(pruned, dense).item() / len(linears)
            recon /= ft_nsamples
            v5_recon_per_layer.append(recon)
            agree_per_layer.append(agree_total / agree_count)
            layers[li] = layer.cpu()
            del pred_masks, comp_norms_li_gpu, linears, layer
            gc.collect(); torch.cuda.empty_cache()
            if li % 4 == 0 or li == num_layers - 1:
                print(f"[{(time.time()-t0):.0f}s]   L{li:2d}: "
                      f"wanda={wanda_recon_per_layer[li]:.6f}  "
                      f"v5={recon:.6f}  "
                      f"Δ={(recon-wanda_recon_per_layer[li])/wanda_recon_per_layer[li]*100:+.1f}%  "
                      f"agree={agree_per_layer[li]:.4f}")

    # --- Phase H: Apply hard V5 masks & save model ---
    print(f"[{(time.time()-t0):.0f}s] Applying V5 hard masks and saving to {save_dir}")
    apply_hard_masks_inplace(model, hypernet, comp_norms_all, DEVICE)
    torch.cuda.empty_cache()
    _fix_generation_config(model)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    torch.save(hypernet.state_dict(), os.path.join(save_dir, "v5_hypernet.pth"))
    check_sparsity(model)

    # --- Save summary JSON ---
    summary = {
        "config": cfg,
        "num_layers": num_layers,
        "prior_source": prior_source,
        "loss_weighting": loss_weighting,
        "exp_decay_tau": exp_decay_tau,
        "freeze_layers_below": freeze_layers_below,
        "loss_weights": loss_weights,
        "prior_recon_per_layer": wanda_recon_per_layer,   # named "wanda_*" internally
        "v5_recon_per_layer": v5_recon_per_layer,
        "mask_agreement_per_layer": agree_per_layer,
        "prior_mean_recon": sum(wanda_recon_per_layer) / num_layers,
        "v5_mean_recon": sum(v5_recon_per_layer) / num_layers,
        "sup_acc_final": last_acc,
        "hypernet_params": n_params_hyper,
        "total_time_s": time.time() - t0,
    }
    with open(os.path.join(save_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[{(time.time()-t0):.0f}s] Training summary saved. TOTAL TIME: "
          f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)

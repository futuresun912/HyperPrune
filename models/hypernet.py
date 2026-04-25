"""Hypernetwork variants used by HyperPrune.

Three architectures share the same input/output contract:

  * Input  — a batch of m=4-element weight groups, the corresponding
    activation norms, optional layer / component embeddings, optional
    row-position, optional Hessian-diagonal proxy, and optional Wanda
    saliency-score channel.

  * Output — logits over the C(4, 2) = 6 valid 2:4 mask patterns, fed
    through Gumbel-Softmax to produce a relaxed mask during training and
    an argmax-hard mask at inference.

The three architectures differ only in how they aggregate information
across groups:

  * :class:`HyperPruneNet` — a 4-layer MLP that processes each group of
    4 weights independently.  Lowest parameter count and the default
    everywhere in the paper.

  * :class:`HyperPruneCNN1D` — three 1-D convolutions along the
    ``groups_per_row`` axis.  Captures correlations between adjacent
    weight groups within the same output row.

  * :class:`HyperPruneCNN2D` — three 2-D convolutions over a
    ``[num_rows, groups_per_row]`` grid.  Captures correlations along
    both axes (e.g. adjacent rows within an attention head).

The legacy ``V5HyperNet`` / ``V5CNNHyperNet`` / ``V5CNN2DHyperNet``
identifiers used internally during development are kept as aliases at
the bottom of this module so existing checkpoints continue to load.
"""

from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# MLP variant (paper default)
# ---------------------------------------------------------------------------
class HyperPruneNet(nn.Module):
    """MLP-based shared context-aware hypernetwork.

    Input per weight group (default 8 dims): ``[w(4), norms(4)]``.
    Optional extra features (each adds 1 dim, except saliency_scores which
    adds ``num_patterns``):

      use_row_pos        normalized row position (row_idx / out_dim).
      use_hessian_diag   Hessian-diagonal proxy (or the real diag(H) when
                         set on the hypernet via ``_real_hessian``).
      use_saliency_scores  per-pattern Wanda saliency softmax, gives the
                         hypernet Wanda's ranked preferences directly.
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
            parts.append(row_pos)
        if self.use_hessian_diag and hessian_diag is not None:
            parts.append(hessian_diag)
        if self.use_saliency_scores and saliency_scores is not None:
            parts.append(saliency_scores)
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

    def forward(self, *args, **kwargs):
        return self.get_mask(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1-D CNN variant (column-wise context)
# ---------------------------------------------------------------------------
class HyperPruneCNN1D(nn.Module):
    """CNN-based hypernetwork: 1-D convolutions along the ``groups_per_row``
    axis to capture spatial correlations between adjacent weight groups
    within the same output row.
    """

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

    def forward(self, *args, **kwargs):
        return self.get_mask(*args, **kwargs)


# ---------------------------------------------------------------------------
# 2-D CNN variant (row × column context)
# ---------------------------------------------------------------------------
class HyperPruneCNN2D(nn.Module):
    """2-D CNN hypernetwork: ``Conv2d`` over the
    ``[num_rows, groups_per_row]`` grid.

    Captures interactions along BOTH axes:

      * column direction (``groups_per_row``): adjacent groups share the
        same output neuron (same as :class:`HyperPruneCNN1D`).
      * row direction (``num_rows``): adjacent output neurons (e.g.
        adjacent rows within an attention head for q/k/v_proj).

    Input is expected as ``[num_rows * groups_per_row, C]`` with groups
    ordered row-major.  Stage B cascade FT already provides this layout
    for contiguous row slices.  When using the 2-D variant, Stage A
    supervised pretraining must sample CONTIGUOUS rows so the row
    neighborhood reflects real adjacency in the weight matrix.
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
        # Tag used by the pruning loop to branch on (2-D requires contiguous rows).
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
            x_4d = x.view(N, C, 1, 1)
            out_4d = self.conv_layers(x_4d)
            out = out_4d.view(N, self.num_patterns)
        else:
            num_rows = N // groups_per_row
            x_4d = x.view(num_rows, groups_per_row, C).permute(2, 0, 1).unsqueeze(0)
            out_4d = self.conv_layers(x_4d)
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

    def forward(self, *args, **kwargs):
        return self.get_mask(*args, **kwargs)


# ---------------------------------------------------------------------------
# Backward-compatible aliases (used internally during development).
# ---------------------------------------------------------------------------
V5HyperNet = HyperPruneNet
V5CNNHyperNet = HyperPruneCNN1D
V5CNN2DHyperNet = HyperPruneCNN2D


__all__ = [
    "HyperPruneNet",
    "HyperPruneCNN1D",
    "HyperPruneCNN2D",
    "V5HyperNet",
    "V5CNNHyperNet",
    "V5CNN2DHyperNet",
]

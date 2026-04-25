"""
Sparse Prior Transfer (Paper Appendix C, Eq. 38-39).

Generates prior masks (Wanda or SparseGPT style) and converts them
to logit biases that can be added to the hypernetwork output before
Gumbel-Softmax sampling.

Default: Wanda (|W|*||x|| importance).
Optional: SparseGPT (approximate inverse-Hessian weighted importance).
"""

import torch
import torch.nn.functional as F
from itertools import combinations


def compute_wanda_prior_mask(weight, inp_norms, n=2, m=4):
    """
    Compute a Wanda-style n:m prior mask for a single weight matrix.

    For each group of m consecutive weights (along the input dimension
    within each output row), keeps the n elements with highest
    |W_ij| * ||x_j||  (Wanda importance score).

    Args:
        weight:    [out_features, in_features] weight matrix
        inp_norms: [in_features] per-feature activation RMS norms
        n, m:      n:m sparsity pattern (default 2:4)

    Returns:
        prior_mask: [out_features, in_features] binary {0,1} tensor
    """
    # Wanda importance: |W| * ||x||  (element-wise)
    importance = weight.abs() * inp_norms.unsqueeze(0)

    # Group into [N_groups, m]
    out_dim, in_dim = weight.shape
    assert in_dim % m == 0
    imp_groups = importance.contiguous().view(-1, m)  # [N, m]

    # For each group, keep top-n by importance
    _, topk_idx = imp_groups.topk(n, dim=-1)  # [N, n]
    mask_groups = torch.zeros_like(imp_groups)
    mask_groups.scatter_(1, topk_idx, 1.0)

    return mask_groups.view(out_dim, in_dim)


def compute_prior_logit_bias(weight, inp_norms, patterns, beta=10.0,
                              n=2, m=4):
    """
    Convert a Wanda prior mask to per-group logit biases (Paper Eq. 38).

    For each weight group i, computes:
        bias_j = log softmax_j( beta * cos_sim(prior_i, pattern_j) )

    This is added to the hypernetwork logits *before* Gumbel-Softmax.

    Args:
        weight:    [out, in] weight matrix
        inp_norms: [in] per-feature activation norms
        patterns:  [K, m] tensor of valid n:m mask patterns
        beta:      sharpness parameter (higher = more peaked)

    Returns:
        logit_bias: [N_groups, K] tensor
    """
    # Get the prior mask in group form
    prior_mask = compute_wanda_prior_mask(weight, inp_norms, n=n, m=m)
    prior_groups = prior_mask.contiguous().view(-1, m)  # [N, m]

    # Cosine similarity between each prior group and each pattern
    # prior_groups: [N, m],  patterns: [K, m]
    prior_norm = prior_groups.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pat_norm = patterns.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # [N, m] @ [m, K] -> [N, K]
    cos_sim = (prior_groups / prior_norm) @ (patterns / pat_norm).T

    # Log-softmax over patterns (Eq. 38 inner term)
    logit_bias = F.log_softmax(beta * cos_sim, dim=-1)

    return logit_bias


def compute_sparsegpt_prior_mask(weight, inp_norms, n=2, m=4):
    """
    Compute a SparseGPT-style n:m prior mask (Paper Table 3).

    Approximates the inverse-Hessian weighted importance:
        importance_j = W_j^2 / (H^{-1})_{jj}

    Without access to the full Hessian, we approximate (H^{-1})_{jj} ≈ 1/||x_j||^2,
    giving importance ≈ W_j^2 * ||x_j||^2.  This is the squared version of
    Wanda's importance and provides a closer proxy to SparseGPT's criterion.

    Args:
        weight:    [out_features, in_features] weight matrix
        inp_norms: [in_features] per-feature activation RMS norms
        n, m:      n:m sparsity pattern (default 2:4)

    Returns:
        prior_mask: [out_features, in_features] binary {0,1} tensor
    """
    # SparseGPT-style importance: W^2 * ||x||^2  (squared Wanda)
    importance = weight.pow(2) * inp_norms.unsqueeze(0).pow(2)

    out_dim, in_dim = weight.shape
    assert in_dim % m == 0
    imp_groups = importance.contiguous().view(-1, m)

    _, topk_idx = imp_groups.topk(n, dim=-1)
    mask_groups = torch.zeros_like(imp_groups)
    mask_groups.scatter_(1, topk_idx, 1.0)

    return mask_groups.view(out_dim, in_dim)


def compute_sparsegpt_prior_logit_bias(weight, inp_norms, patterns, beta=10.0,
                                        n=2, m=4):
    """
    Convert a SparseGPT-style prior mask to per-group logit biases (Eq. 38).

    Same interface as compute_prior_logit_bias but uses squared importance.
    """
    prior_mask = compute_sparsegpt_prior_mask(weight, inp_norms, n=n, m=m)
    prior_groups = prior_mask.contiguous().view(-1, m)

    prior_norm = prior_groups.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    pat_norm = patterns.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    cos_sim = (prior_groups / prior_norm) @ (patterns / pat_norm).T
    logit_bias = F.log_softmax(beta * cos_sim, dim=-1)

    return logit_bias

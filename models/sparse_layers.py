import torch

# Max groups per chunk.  For hidden_dim=256 hypernetwork, each group
# needs ~132*256*4 bytes ≈ 135 KB of intermediate activations.
# 500K groups ≈ 500 MB peak, safe on any GPU.
DEFAULT_CHUNK_SIZE = 50_000


def weight_to_groups(weight: torch.Tensor, m=4):
    """Reshape [Out, In] weight matrix into [N, m] groups for n:m masking."""
    if weight.shape[-1] % m != 0:
        raise ValueError(f"Weight dim {weight.shape[-1]} must be divisible by {m}.")
    return weight.contiguous().view(-1, m)


def groups_to_weight(groups: torch.Tensor, original_shape: torch.Size):
    """Reshape [N, m] groups back to original weight shape."""
    return groups.view(original_shape)


def get_24_mask_for_layer(weight, layer_idx, comp_idx, hypernet, tau=1.0, hard=False,
                          prior_bias=None, chunk_size=DEFAULT_CHUNK_SIZE):
    """
    Generate a full 2:4 mask for a weight matrix using the hypernetwork.

    Processes weight groups in chunks to bound GPU memory.  For LLaMA-2-7B
    gate_proj (11008×4096), there are ~11.3M groups — processing all at
    once would need ~11 GB for the 256-dim MLP intermediates.  Chunking
    to 500K groups keeps peak usage at ~500 MB.

    Args:
        prior_bias: optional [N_groups, num_patterns] logit bias (Eq. 38).
        chunk_size: max groups per forward pass through the hypernetwork.
    Returns: mask of same shape as weight.
    """
    original_shape = weight.shape
    w_groups = weight_to_groups(weight)
    N = w_groups.shape[0]

    if N <= chunk_size:
        # Small enough to process in one shot
        mask_groups = hypernet.get_mask(
            w_groups, layer_idx, comp_idx, tau=tau, hard=hard,
            prior_bias=prior_bias,
        )
    else:
        # Process in chunks
        chunks = []
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            pb_chunk = prior_bias[start:end] if prior_bias is not None else None
            chunk_mask = hypernet.get_mask(
                w_groups[start:end], layer_idx, comp_idx,
                tau=tau, hard=hard, prior_bias=pb_chunk,
            )
            chunks.append(chunk_mask)
        mask_groups = torch.cat(chunks, dim=0)

    return groups_to_weight(mask_groups, original_shape)

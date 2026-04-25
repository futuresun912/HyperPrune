"""HyperPrune model components.

Public API:

    >>> from models.hypernet import HyperPruneNet, HyperPruneCNN1D, HyperPruneCNN2D
    >>> from models.sparse_layers import weight_to_groups, get_24_mask_for_layer
    >>> from models.sparse_prior import compute_prior_logit_bias

The legacy ``V5HyperNet`` / ``V5CNNHyperNet`` / ``V5CNN2DHyperNet`` names
are re-exported from :mod:`models.hypernet` so checkpoints saved during
the paper's experimental phase continue to load.
"""

from .hypernet import (
    HyperPruneNet,
    HyperPruneCNN1D,
    HyperPruneCNN2D,
    V5HyperNet,
    V5CNNHyperNet,
    V5CNN2DHyperNet,
)
from .sparse_layers import weight_to_groups, get_24_mask_for_layer

__all__ = [
    "HyperPruneNet",
    "HyperPruneCNN1D",
    "HyperPruneCNN2D",
    "V5HyperNet",
    "V5CNNHyperNet",
    "V5CNN2DHyperNet",
    "weight_to_groups",
    "get_24_mask_for_layer",
]

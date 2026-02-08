"""Importance estimation for channel/filter ranking.

Provides factory functions to create importance estimators from Torch-Pruning.
Supports magnitude-based (L1/L2), Taylor expansion, Hessian-based, and random
importance criteria.
"""

import logging
from typing import Optional

import torch_pruning as tp

logger = logging.getLogger(__name__)

# Supported importance methods and their descriptions
IMPORTANCE_METHODS = {
    "magnitude": "L-p norm of grouped weights (no calibration data needed)",
    "taylor": "First-order Taylor expansion (requires forward-backward pass)",
    "hessian": "Hessian diagonal approximation (requires per-sample gradients)",
    "random": "Random importance scores (baseline for comparison)",
}


def get_importance_estimator(
    method: str = "magnitude",
    p: int = 2,
    group_reduction: str = "mean",
    normalizer: str = "mean",
    bias: bool = False,
) -> tp.importance.Importance:
    """Create an importance estimator for channel ranking.

    Args:
        method: Importance method. One of 'magnitude', 'taylor', 'hessian', 'random'.
        p: Norm degree for magnitude importance (1 for L1, 2 for L2).
        group_reduction: How to aggregate importance across layers in a group.
            Options: 'mean', 'sum', 'max', 'prod', 'first', 'gate'.
        normalizer: Score normalization method.
            Options: 'mean', 'sum', 'max', 'standarization', 'gaussian', 'lamp'.
        bias: Whether to include bias parameters in importance computation.

    Returns:
        A Torch-Pruning importance estimator instance.

    Raises:
        ValueError: If the method is not recognized.
    """
    if method not in IMPORTANCE_METHODS:
        raise ValueError(
            f"Unknown importance method '{method}'. "
            f"Choose from: {list(IMPORTANCE_METHODS.keys())}"
        )

    if method == "magnitude":
        importance = tp.importance.GroupMagnitudeImportance(
            p=p,
            group_reduction=group_reduction,
            normalizer=normalizer,
            bias=bias,
        )
    elif method == "taylor":
        importance = tp.importance.GroupTaylorImportance(
            group_reduction=group_reduction,
            normalizer=normalizer,
            bias=bias,
        )
    elif method == "hessian":
        importance = tp.importance.GroupHessianImportance(
            group_reduction=group_reduction,
            normalizer=normalizer,
            bias=bias,
        )
    elif method == "random":
        importance = tp.importance.RandomImportance()

    logger.info("Created '%s' importance estimator (p=%d, reduction=%s, normalizer=%s)",
                method, p, group_reduction, normalizer)
    return importance

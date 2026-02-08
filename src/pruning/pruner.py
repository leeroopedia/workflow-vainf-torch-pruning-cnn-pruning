"""Pruner creation and execution for structural CNN pruning.

Wraps Torch-Pruning's high-level pruner APIs (BasePruner, GroupNormPruner)
into a clean interface for the workflow.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch_pruning as tp

logger = logging.getLogger(__name__)

# Available pruner types
PRUNER_TYPES = {
    "group_norm": "GroupNormPruner - uses group-norm regularization (recommended)",
    "magnitude": "MagnitudePruner - standard magnitude-based pruning",
    "bn_scale": "BNScalePruner - uses batch normalization scaling factors",
    "growing_reg": "GrowingRegPruner - progressive regularization growth",
}


def create_pruner(
    model: nn.Module,
    example_inputs: torch.Tensor,
    importance: tp.importance.Importance,
    pruner_type: str = "group_norm",
    pruning_ratio: float = 0.5,
    global_pruning: bool = False,
    iterative_steps: int = 1,
    max_pruning_ratio: float = 1.0,
    round_to: Optional[int] = None,
    ignored_layers: Optional[List[nn.Module]] = None,
    channel_groups: Optional[Dict[nn.Module, int]] = None,
    unwrapped_parameters: Optional[Dict[nn.Parameter, int]] = None,
    output_transform: Optional[Callable] = None,
) -> tp.pruner.BasePruner:
    """Create a high-level pruner with the given configuration.

    The pruner internally constructs the DepGraph, discovers all pruning
    groups, and prepares the pruning plan.

    Args:
        model: The model to prune.
        example_inputs: Dummy inputs for dependency graph tracing.
        importance: Importance estimator for channel ranking.
        pruner_type: Type of pruner. One of 'group_norm', 'magnitude',
            'bn_scale', 'growing_reg'.
        pruning_ratio: Fraction of channels to remove per layer (0.0 to 1.0).
        global_pruning: If True, rank channels globally across all layers.
            If False, prune uniformly per layer.
        iterative_steps: Number of iterative pruning steps.
        max_pruning_ratio: Maximum allowed pruning ratio per layer.
        round_to: Round channel counts to multiples of this value (e.g., 8).
        ignored_layers: Modules to exclude from pruning.
        channel_groups: Mapping of modules to channel group counts.
        unwrapped_parameters: Standalone nn.Parameters with pruning dimensions.
        output_transform: Function to transform model output for tracing.

    Returns:
        A configured Torch-Pruning pruner instance.
    """
    if pruner_type not in PRUNER_TYPES:
        raise ValueError(
            f"Unknown pruner type '{pruner_type}'. "
            f"Choose from: {list(PRUNER_TYPES.keys())}"
        )

    common_kwargs = dict(
        model=model,
        example_inputs=example_inputs,
        importance=importance,
        iterative_steps=iterative_steps,
        pruning_ratio=pruning_ratio,
        global_pruning=global_pruning,
        max_pruning_ratio=max_pruning_ratio,
        round_to=round_to,
        ignored_layers=ignored_layers or [],
        channel_groups=channel_groups or {},
        unwrapped_parameters=unwrapped_parameters,
        output_transform=output_transform,
    )

    if pruner_type == "group_norm":
        pruner = tp.pruner.GroupNormPruner(**common_kwargs)
    elif pruner_type == "magnitude":
        pruner = tp.pruner.MagnitudePruner(**common_kwargs)
    elif pruner_type == "bn_scale":
        pruner = tp.pruner.BNScalePruner(**common_kwargs)
    elif pruner_type == "growing_reg":
        pruner = tp.pruner.GrowingRegPruner(**common_kwargs)

    logger.info(
        "Created %s pruner (ratio=%.2f, global=%s, steps=%d)",
        pruner_type, pruning_ratio, global_pruning, iterative_steps
    )
    return pruner


def execute_pruning(
    pruner: tp.pruner.BasePruner,
    model: nn.Module,
    interactive: bool = False,
) -> None:
    """Execute one round of structural pruning.

    This scans all dependency groups, computes importance scores, determines
    which channel indices to remove, and physically resizes the weight tensors.
    After pruning, the model is a genuinely smaller network.

    Args:
        pruner: A configured Torch-Pruning pruner.
        model: The model being pruned (modified in-place).
        interactive: If True, iterate over groups manually (useful for
            inspection). If False, prune all groups in one call.
    """
    if interactive:
        for group in pruner.step(interactive=True):
            logger.debug("Pruning group: %s", group)
            group.prune()
    else:
        pruner.step()

    # Handle ViT hidden_dim update after pruning
    try:
        from torchvision.models.vision_transformer import VisionTransformer
        if isinstance(model, VisionTransformer):
            model.hidden_dim = model.conv_proj.out_channels
            logger.info("Updated VisionTransformer hidden_dim to %d",
                        model.hidden_dim)
    except ImportError:
        pass

    logger.info("Pruning step completed successfully")

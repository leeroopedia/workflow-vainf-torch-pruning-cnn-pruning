"""Model measurement utilities for FLOPs, parameter counts, and comparisons.

Uses Torch-Pruning's built-in op counter which supports all standard PyTorch
layers including convolutions, linear, batch norm, and attention.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch_pruning as tp

logger = logging.getLogger(__name__)


@dataclass
class ModelStats:
    """Container for model statistics."""
    flops: float  # in MACs
    params: int   # parameter count
    flops_str: str
    params_str: str


def _format_count(count: float, unit_type: str = "params") -> str:
    """Format a large number with appropriate suffix."""
    if unit_type == "flops":
        if count >= 1e9:
            return f"{count / 1e9:.2f} GMACs"
        elif count >= 1e6:
            return f"{count / 1e6:.2f} MMACs"
        else:
            return f"{count / 1e3:.2f} KMACs"
    else:
        if count >= 1e6:
            return f"{count / 1e6:.2f}M"
        elif count >= 1e3:
            return f"{count / 1e3:.2f}K"
        else:
            return f"{int(count)}"


def measure_model(
    model: nn.Module,
    example_inputs: torch.Tensor,
) -> ModelStats:
    """Measure FLOPs and parameter count of a model.

    Args:
        model: The model to measure.
        example_inputs: Dummy inputs matching the model's expected input.

    Returns:
        ModelStats with FLOPs and parameter counts.
    """
    flops, params = tp.utils.count_ops_and_params(model, example_inputs)

    stats = ModelStats(
        flops=flops,
        params=params,
        flops_str=_format_count(flops, "flops"),
        params_str=_format_count(params, "params"),
    )

    logger.info("Model stats: %s FLOPs, %s params", stats.flops_str, stats.params_str)
    return stats


def compare_models(
    before: ModelStats,
    after: ModelStats,
) -> str:
    """Generate a comparison report between original and pruned models.

    Args:
        before: Stats of the original model.
        after: Stats of the pruned model.

    Returns:
        A formatted comparison string.
    """
    flops_reduction = (1 - after.flops / before.flops) * 100 if before.flops > 0 else 0
    params_reduction = (1 - after.params / before.params) * 100 if before.params > 0 else 0

    report = (
        f"Pruning Results:\n"
        f"  FLOPs:  {before.flops_str} -> {after.flops_str} "
        f"({flops_reduction:.1f}% reduction)\n"
        f"  Params: {before.params_str} -> {after.params_str} "
        f"({params_reduction:.1f}% reduction)"
    )

    logger.info(report)
    return report

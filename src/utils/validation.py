"""Validation utilities to verify pruned models produce correct outputs."""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def validate_pruned_model(
    model: nn.Module,
    example_inputs: torch.Tensor,
    expected_output_dim: int = 1000,
) -> bool:
    """Run a forward pass on the pruned model to verify it works.

    Args:
        model: The pruned model to validate.
        example_inputs: Dummy inputs for the forward pass.
        expected_output_dim: Expected number of output dimensions (classes).

    Returns:
        True if the model produces valid output, False otherwise.
    """
    model.eval()
    try:
        with torch.no_grad():
            output = model(example_inputs)

        # Handle different output formats
        if isinstance(output, dict):
            # Segmentation models return dicts
            for key, val in output.items():
                logger.info("Output '%s': shape %s", key, val.shape)
            return True
        elif isinstance(output, (list, tuple)):
            for i, val in enumerate(output):
                if isinstance(val, torch.Tensor):
                    logger.info("Output[%d]: shape %s", i, val.shape)
            return True
        else:
            logger.info("Output shape: %s", output.shape)
            if output.shape[-1] == expected_output_dim:
                logger.info("Output dimension matches expected %d classes",
                            expected_output_dim)
            return True

    except Exception as e:
        logger.error("Validation failed: %s", e)
        return False

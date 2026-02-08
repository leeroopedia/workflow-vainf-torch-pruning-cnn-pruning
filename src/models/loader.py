"""Load pretrained CNN models and configure ignored layers for pruning.

Supports all torchvision classification models (ResNet, VGG, DenseNet,
EfficientNet, MobileNet, ConvNeXt, etc.) and detection/segmentation models
with appropriate head exclusion.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger(__name__)

# Map of model names to their torchvision constructor and any special kwargs.
# Only a representative subset is listed; users can pass any torchvision name.
_SPECIAL_KWARGS = {
    "googlenet": {"aux_logits": False},
    "inception_v3": {"aux_logits": False},
}

_SEGMENTATION_MODELS = {
    "fcn_resnet50", "fcn_resnet101",
    "deeplabv3_resnet50", "deeplabv3_resnet101", "deeplabv3_mobilenet_v3_large",
    "lraspp_mobilenet_v3_large",
}


def load_model(
    model_name: str,
    pretrained: bool = True,
    num_classes: int = 1000,
    device: str = "cpu",
) -> nn.Module:
    """Load a torchvision model by name.

    Args:
        model_name: Name of the torchvision model (e.g., 'resnet50', 'vgg16_bn').
        pretrained: Whether to load pretrained ImageNet weights.
        num_classes: Number of output classes (only used if not pretrained).
        device: Device to place the model on.

    Returns:
        The loaded nn.Module in eval mode.
    """
    # Try classification models first, then segmentation, then detection
    constructor = None
    for module in [tv_models, tv_models.segmentation, tv_models.detection]:
        constructor = getattr(module, model_name, None)
        if constructor is not None:
            break

    if constructor is None:
        raise ValueError(
            f"Model '{model_name}' not found in torchvision. "
            f"Check torchvision.models for available architectures."
        )

    kwargs = _SPECIAL_KWARGS.get(model_name, {})

    if pretrained:
        weights_param = "weights"
        # Use the default weights string for newer torchvision API
        try:
            model = constructor(weights="DEFAULT", **kwargs)
        except TypeError:
            # Fallback for older torchvision versions
            model = constructor(pretrained=True, **kwargs)
    else:
        model = constructor(weights=None, **kwargs)

    model = model.to(device).eval()

    # Ensure all parameters have gradients enabled (needed for dependency tracing)
    for p in model.parameters():
        p.requires_grad_(True)

    logger.info("Loaded model '%s' with %s weights on %s", model_name,
                "pretrained" if pretrained else "random", device)
    return model


def get_example_inputs(
    model_name: str,
    batch_size: int = 1,
    device: str = "cpu",
) -> torch.Tensor:
    """Create appropriate example inputs for dependency graph tracing.

    Args:
        model_name: Name of the model (determines input resolution).
        batch_size: Batch size for the dummy input.
        device: Device for the tensor.

    Returns:
        A dummy input tensor with the correct spatial dimensions.
    """
    if "inception" in model_name:
        spatial = 299
    else:
        spatial = 224

    example_inputs = torch.randn(batch_size, 3, spatial, spatial, device=device)
    return example_inputs


def get_ignored_layers(
    model: nn.Module,
    model_name: str,
    num_classes: int = 1000,
) -> Tuple[List[nn.Module], Dict[nn.Module, int], Optional[int]]:
    """Identify layers to ignore during pruning and configure channel groups.

    The final classification layer is always ignored to preserve the output
    dimensionality. For ViTs from torchvision, multi-head attention modules
    are registered with channel groups to respect head constraints.

    Args:
        model: The loaded model.
        model_name: Name of the model architecture.
        num_classes: Expected number of output classes.

    Returns:
        A tuple of (ignored_layers, channel_groups, round_to):
        - ignored_layers: Modules that should not be pruned.
        - channel_groups: Mapping of modules to their channel group count.
        - round_to: Optional value to round channel counts to.
    """
    from torchvision.models.vision_transformer import VisionTransformer

    ignored_layers: List[nn.Module] = []
    channel_groups: Dict[nn.Module, int] = {}
    round_to: Optional[int] = None

    # Ignore the final classifier layer (output dimension must be preserved)
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.out_features == num_classes:
            ignored_layers.append(m)

    # Handle detection model heads
    if "ssd" in model_name:
        if hasattr(model, "head"):
            ignored_layers.append(model.head)
    if "fasterrcnn" in model_name:
        ignored_layers.extend([
            model.rpn.head.cls_logits,
            model.rpn.head.bbox_pred,
            model.backbone.fpn,
            model.roi_heads,
        ])
    if model_name == "fcos_resnet50_fpn":
        ignored_layers.extend([
            model.head.classification_head.cls_logits,
            model.head.regression_head.bbox_reg,
            model.head.regression_head.bbox_ctrness,
        ])

    # Handle ViT multi-head attention channel groups
    if isinstance(model, VisionTransformer):
        for m in model.modules():
            if isinstance(m, nn.MultiheadAttention):
                channel_groups[m] = m.num_heads

    n_ignored = len(ignored_layers)
    n_groups = len(channel_groups)
    logger.info("Configured %d ignored layers, %d channel groups, round_to=%s",
                n_ignored, n_groups, round_to)

    return ignored_layers, channel_groups, round_to

#!/usr/bin/env python3
"""Prune a torchvision CNN model using structural pruning.

This is the main entry point for the CNN pruning workflow. It loads a
pretrained model, configures the pruner, executes pruning, validates the
result, and optionally saves the pruned model.

Usage:
    python scripts/prune.py --model resnet50 --pruning-ratio 0.5
    python scripts/prune.py --config config/default.yaml
    python scripts/prune.py --model vgg16_bn --pruning-ratio 0.3 --global-pruning
    python scripts/prune.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import load_model, get_example_inputs, get_ignored_layers
from src.pruning.importance import get_importance_estimator
from src.pruning.pruner import create_pruner, execute_pruning
from src.utils.measurement import measure_model, compare_models
from src.utils.validation import validate_pruned_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model options
    parser.add_argument(
        "--model", type=str, default="resnet50",
        help="Torchvision model name (default: resnet50)",
    )
    parser.add_argument(
        "--pretrained", action="store_true", default=True,
        help="Load pretrained weights (default: True)",
    )
    parser.add_argument(
        "--num-classes", type=int, default=1000,
        help="Number of output classes (default: 1000)",
    )

    # Pruning options
    parser.add_argument(
        "--pruning-ratio", type=float, default=0.5,
        help="Fraction of channels to remove (default: 0.5)",
    )
    parser.add_argument(
        "--importance", type=str, default="magnitude",
        choices=["magnitude", "taylor", "hessian", "random"],
        help="Importance criterion (default: magnitude)",
    )
    parser.add_argument(
        "--pruner-type", type=str, default="group_norm",
        choices=["group_norm", "magnitude", "bn_scale", "growing_reg"],
        help="Pruner type (default: group_norm)",
    )
    parser.add_argument(
        "--global-pruning", action="store_true", default=False,
        help="Use global cross-layer ranking instead of per-layer",
    )
    parser.add_argument(
        "--iterative-steps", type=int, default=1,
        help="Number of iterative pruning steps (default: 1)",
    )
    parser.add_argument(
        "--round-to", type=int, default=None,
        help="Round channels to multiples of this value",
    )
    parser.add_argument(
        "--norm-degree", type=int, default=2,
        help="Norm degree for magnitude importance (1=L1, 2=L2, default: 2)",
    )
    parser.add_argument(
        "--interactive", action="store_true", default=False,
        help="Use interactive pruning mode to inspect each group",
    )

    # Output options
    parser.add_argument(
        "--save-model", action="store_true", default=False,
        help="Save the pruned model to disk",
    )
    parser.add_argument(
        "--save-path", type=str, default="outputs/",
        help="Directory to save the pruned model (default: outputs/)",
    )

    # Config file (overrides CLI args if provided)
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (overrides other CLI args)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config file if specified
    if args.config:
        cfg = load_config(args.config)
        model_name = cfg.get("model", {}).get("name", args.model)
        pretrained = cfg.get("model", {}).get("pretrained", args.pretrained)
        num_classes = cfg.get("model", {}).get("num_classes", args.num_classes)
        pruning_ratio = cfg.get("pruning", {}).get("pruning_ratio", args.pruning_ratio)
        importance_method = cfg.get("pruning", {}).get("method", args.importance)
        pruner_type = cfg.get("pruning", {}).get("pruner_type", args.pruner_type)
        global_pruning = cfg.get("pruning", {}).get("global_pruning", args.global_pruning)
        iterative_steps = cfg.get("pruning", {}).get("iterative_steps", args.iterative_steps)
        round_to = cfg.get("pruning", {}).get("round_to", args.round_to)
        norm_degree = cfg.get("pruning", {}).get("importance", {}).get("p", args.norm_degree)
        group_reduction = cfg.get("pruning", {}).get("importance", {}).get("group_reduction", "mean")
        normalizer = cfg.get("pruning", {}).get("importance", {}).get("normalizer", "mean")
        interactive = cfg.get("output", {}).get("interactive", args.interactive)
        save_model = cfg.get("output", {}).get("save_model", args.save_model)
        save_path = cfg.get("output", {}).get("save_path", args.save_path)
    else:
        model_name = args.model
        pretrained = args.pretrained
        num_classes = args.num_classes
        pruning_ratio = args.pruning_ratio
        importance_method = args.importance
        pruner_type = args.pruner_type
        global_pruning = args.global_pruning
        iterative_steps = args.iterative_steps
        round_to = args.round_to
        norm_degree = args.norm_degree
        group_reduction = "mean"
        normalizer = "mean"
        interactive = args.interactive
        save_model = args.save_model
        save_path = args.save_path

    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("=" * 60)
    logger.info("CNN Structural Pruning Workflow")
    logger.info("=" * 60)

    # Step 1: Load pretrained model
    logger.info("[Step 1/7] Loading pretrained model: %s", model_name)
    model = load_model(model_name, pretrained=pretrained, num_classes=num_classes, device="cpu")
    example_inputs = get_example_inputs(model_name, device="cpu")

    # Measure baseline
    logger.info("[Step 1/7] Measuring baseline model...")
    baseline_stats = measure_model(model, example_inputs)
    logger.info("Baseline: %s FLOPs, %s params", baseline_stats.flops_str, baseline_stats.params_str)

    # Step 2: Configure ignored layers
    logger.info("[Step 2/7] Configuring ignored layers and channel groups...")
    ignored_layers, channel_groups, auto_round_to = get_ignored_layers(
        model, model_name, num_classes=num_classes
    )
    if round_to is None:
        round_to = auto_round_to

    # Step 3: Select importance criterion
    logger.info("[Step 3/7] Creating importance estimator: %s (p=%d)", importance_method, norm_degree)
    importance = get_importance_estimator(
        method=importance_method,
        p=norm_degree,
        group_reduction=group_reduction,
        normalizer=normalizer,
    )

    # Step 4: Initialize pruner
    logger.info("[Step 4/7] Initializing pruner: %s (ratio=%.2f, global=%s)",
                pruner_type, pruning_ratio, global_pruning)
    pruner = create_pruner(
        model=model,
        example_inputs=example_inputs,
        importance=importance,
        pruner_type=pruner_type,
        pruning_ratio=pruning_ratio,
        global_pruning=global_pruning,
        iterative_steps=iterative_steps,
        round_to=round_to,
        ignored_layers=ignored_layers,
        channel_groups=channel_groups,
    )

    # Step 5: Execute pruning
    logger.info("[Step 5/7] Executing structural pruning...")
    for step_i in range(iterative_steps):
        if iterative_steps > 1:
            logger.info("  Pruning iteration %d/%d", step_i + 1, iterative_steps)
        execute_pruning(pruner, model, interactive=interactive)

    # Step 6: Validate and measure
    logger.info("[Step 6/7] Validating pruned model...")
    is_valid = validate_pruned_model(model, example_inputs, expected_output_dim=num_classes)
    if not is_valid:
        logger.error("Pruned model validation failed!")
        sys.exit(1)

    pruned_stats = measure_model(model, example_inputs)
    report = compare_models(baseline_stats, pruned_stats)
    logger.info("\n%s", report)

    # Step 7: Save pruned model
    if save_model:
        logger.info("[Step 7/7] Saving pruned model...")
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        output_path = save_dir / f"{model_name}_pruned_{pruning_ratio:.2f}.pt"

        model.zero_grad()
        torch.save(model, output_path)
        logger.info("Saved pruned model to: %s", output_path)
    else:
        logger.info("[Step 7/7] Skipping model save (use --save-model to save)")

    logger.info("=" * 60)
    logger.info("CNN Pruning workflow completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

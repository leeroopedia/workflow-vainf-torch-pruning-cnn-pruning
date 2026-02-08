#!/usr/bin/env python3
"""Benchmark pruning across multiple torchvision models.

Runs structural pruning on a list of models and reports the FLOPs and
parameter reduction for each. Useful for evaluating pruning effectiveness
across architectures.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --models resnet18 resnet50 vgg16_bn
    python scripts/benchmark.py --pruning-ratio 0.3
    python scripts/benchmark.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import load_model, get_example_inputs, get_ignored_layers
from src.pruning.importance import get_importance_estimator
from src.pruning.pruner import create_pruner, execute_pruning
from src.utils.measurement import measure_model, compare_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODELS = [
    "resnet18",
    "resnet50",
    "vgg16_bn",
    "densenet121",
    "mobilenet_v2",
    "efficientnet_b0",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help=f"Models to benchmark (default: {DEFAULT_MODELS})",
    )
    parser.add_argument(
        "--pruning-ratio", type=float, default=0.5,
        help="Pruning ratio to apply (default: 0.5)",
    )
    parser.add_argument(
        "--importance", type=str, default="magnitude",
        choices=["magnitude", "taylor", "hessian", "random"],
        help="Importance criterion (default: magnitude)",
    )
    parser.add_argument(
        "--global-pruning", action="store_true", default=False,
        help="Use global pruning strategy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 70)
    logger.info("CNN Pruning Benchmark")
    logger.info("Models: %s", ", ".join(args.models))
    logger.info("Pruning ratio: %.2f | Importance: %s | Global: %s",
                args.pruning_ratio, args.importance, args.global_pruning)
    logger.info("=" * 70)

    results = []

    for model_name in args.models:
        logger.info("\n--- %s ---", model_name)
        try:
            model = load_model(model_name, pretrained=False, device="cpu")
            example_inputs = get_example_inputs(model_name, device="cpu")
            ignored_layers, channel_groups, round_to = get_ignored_layers(
                model, model_name
            )

            baseline = measure_model(model, example_inputs)

            importance = get_importance_estimator(method=args.importance)
            pruner = create_pruner(
                model=model,
                example_inputs=example_inputs,
                importance=importance,
                pruning_ratio=args.pruning_ratio,
                global_pruning=args.global_pruning,
                ignored_layers=ignored_layers,
                channel_groups=channel_groups,
                round_to=round_to,
            )

            execute_pruning(pruner, model)
            pruned = measure_model(model, example_inputs)
            report = compare_models(baseline, pruned)

            flops_reduction = (1 - pruned.flops / baseline.flops) * 100
            params_reduction = (1 - pruned.params / baseline.params) * 100

            results.append({
                "model": model_name,
                "status": "OK",
                "baseline_flops": baseline.flops_str,
                "pruned_flops": pruned.flops_str,
                "flops_reduction": f"{flops_reduction:.1f}%",
                "baseline_params": baseline.params_str,
                "pruned_params": pruned.params_str,
                "params_reduction": f"{params_reduction:.1f}%",
            })
            logger.info(report)

        except Exception as e:
            logger.error("Failed to prune %s: %s", model_name, e)
            results.append({"model": model_name, "status": f"FAILED: {e}"})

    # Print summary table
    logger.info("\n" + "=" * 70)
    logger.info("BENCHMARK SUMMARY")
    logger.info("=" * 70)
    header = f"{'Model':<25} {'FLOPs Reduction':<18} {'Params Reduction':<18} {'Status'}"
    logger.info(header)
    logger.info("-" * 70)
    for r in results:
        if r["status"] == "OK":
            logger.info(
                f"{r['model']:<25} {r['flops_reduction']:<18} {r['params_reduction']:<18} {r['status']}"
            )
        else:
            logger.info(f"{r['model']:<25} {'N/A':<18} {'N/A':<18} {r['status']}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

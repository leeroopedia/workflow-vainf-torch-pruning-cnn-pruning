# CNN Structural Pruning with Torch-Pruning

> Remove entire filters and channels from CNN models to produce genuinely smaller, faster networks using the DepGraph algorithm.

## Overview

### What is this?

This workflow takes a pretrained convolutional neural network (CNN) and removes entire filters/channels from it using structural pruning. Unlike weight masking (which just zeroes out values), structural pruning physically removes parameters, resulting in a smaller model that runs faster on standard hardware without any special sparse-computation libraries.

### Why use this?

Deploying large CNN models on resource-constrained devices (mobile, edge, embedded) or reducing cloud inference costs requires smaller models. Manual architecture design is tedious and error-prone due to complex inter-layer dependencies. This workflow automates the process: it discovers which layers are structurally coupled, ranks channels by importance, and removes the least important ones while keeping the network functional.

### When to use this?

Use this workflow when you have a pretrained CNN and need to reduce its computational cost (FLOPs) and memory footprint (parameters) for deployment. This is the recommended starting point for users new to the [Torch-Pruning](https://github.com/VainF/Torch-Pruning) library.

**Example use cases:**
- Compress a ResNet-50 to run on a mobile device
- Reduce inference cost of a VGG model by 50-70%
- Create a smaller EfficientNet variant for edge deployment
- Benchmark pruning effectiveness across multiple architectures

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.12+
- GPU optional (CPU works for pruning; GPU recommended for fine-tuning)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vainf-torch-pruning-cnn-pruning.git
cd workflow-vainf-torch-pruning-cnn-pruning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Prune ResNet-50 with 50% channel removal (default)
python scripts/prune.py --model resnet50

# Prune VGG-16 with batch norm, 30% ratio, and save the result
python scripts/prune.py --model vgg16_bn --pruning-ratio 0.3 --save-model

# Use global pruning with L1 importance
python scripts/prune.py --model resnet50 --global-pruning --norm-degree 1

# Use a config file
python scripts/prune.py --config config/default.yaml
```

---

## Project Structure

```
workflow-vainf-torch-pruning-cnn-pruning/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default pruning configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py           # Model loading and ignored-layer config
│   ├── pruning/
│   │   ├── __init__.py
│   │   ├── importance.py       # Importance criterion factory
│   │   └── pruner.py           # Pruner creation and execution
│   └── utils/
│       ├── __init__.py
│       ├── measurement.py      # FLOPs and parameter counting
│       └── validation.py       # Post-pruning model validation
├── scripts/
│   ├── prune.py                # Main pruning entry point
│   └── benchmark.py            # Multi-model benchmark runner
└── .gitignore
```

**Why this structure?** CNN pruning is a model compression task that involves distinct responsibilities: loading models, configuring pruning strategies, executing pruning, and validating results. The `src/` directory separates these concerns into `models/`, `pruning/`, and `utils/`, while `scripts/` provides user-facing entry points. This matches common ML tooling conventions and scales well as you add new importance criteria or model families.

---

## Configuration

You can configure the workflow via CLI flags or a YAML config file.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Model name | `--model` | Any torchvision model (e.g., `resnet50`, `vgg16_bn`, `densenet121`) | `resnet50` |
| Pruning ratio | `--pruning-ratio` | Fraction of channels to remove per layer (0.0-1.0) | `0.5` |
| Importance | `--importance` | Channel ranking method: `magnitude`, `taylor`, `hessian`, `random` | `magnitude` |
| Pruner type | `--pruner-type` | Pruning algorithm: `group_norm`, `magnitude`, `bn_scale`, `growing_reg` | `group_norm` |
| Global pruning | `--global-pruning` | Rank channels globally across all layers | `False` |
| Norm degree | `--norm-degree` | L-p norm for magnitude importance (1=L1, 2=L2) | `2` |
| Iterative steps | `--iterative-steps` | Number of progressive pruning rounds | `1` |
| Round to | `--round-to` | Align channel counts to multiples (e.g., 8 for hardware) | `None` |
| Save model | `--save-model` | Save the pruned model to disk | `False` |

### YAML Config Example

```yaml
model:
  name: "resnet50"
  pretrained: true

pruning:
  method: "magnitude"
  pruner_type: "group_norm"
  pruning_ratio: 0.5
  global_pruning: false
  importance:
    p: 2
    group_reduction: "mean"

output:
  save_model: true
  save_path: "outputs/"
```

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 7 steps, matching the [Torch-Pruning](https://github.com/VainF/Torch-Pruning) DepGraph pipeline:

1. **Load Pretrained Model** - Load any torchvision CNN and measure baseline FLOPs/params.
2. **Configure Ignored Layers** - Automatically identify layers that must not be pruned (e.g., the final classifier).
3. **Select Importance Criterion** - Choose how to rank channels (L1/L2 magnitude, Taylor, Hessian, or random).
4. **Initialize Pruner** - Build the dependency graph and prepare the pruning plan.
5. **Execute Pruning** - Remove the least important channels across all coupled layers.
6. **Validate and Measure** - Verify the pruned model runs correctly and report size reduction.
7. **Save and Fine-tune** - Optionally save the pruned model for downstream fine-tuning.

### Benchmarking Multiple Models

```bash
# Benchmark default set of models
python scripts/benchmark.py

# Benchmark specific models with 30% pruning
python scripts/benchmark.py --models resnet18 resnet50 mobilenet_v2 --pruning-ratio 0.3

# Use global pruning strategy
python scripts/benchmark.py --global-pruning
```

### Supported Models

All torchvision classification models are supported, including:

- **ResNet family**: resnet18, resnet34, resnet50, resnet101, resnet152, resnext50_32x4d, wide_resnet50_2
- **VGG family**: vgg11, vgg13, vgg16, vgg19 (with and without batch norm)
- **DenseNet**: densenet121, densenet169, densenet201, densenet161
- **EfficientNet**: efficientnet_b0 through b7, efficientnet_v2_s/m/l
- **MobileNet**: mobilenet_v2, mobilenet_v3_small, mobilenet_v3_large
- **Others**: googlenet, inception_v3, squeezenet, mnasnet, regnet, convnext, alexnet
- **Vision Transformers**: vit_b_16, vit_b_32, vit_l_16, vit_l_32 (with automatic channel group config)

### Importance Methods Explained

| Method | Data Required | Speed | Best For |
|--------|--------------|-------|----------|
| `magnitude` | None | Fast | General-purpose pruning, quick experiments |
| `taylor` | Calibration batch | Medium | Gradient-informed pruning with calibration data |
| `hessian` | Per-sample gradients | Slow | Most accurate ranking, production pruning |
| `random` | None | Fast | Baseline comparison |

### Fine-Tuning After Pruning

After pruning, accuracy drops. Fine-tune the pruned model to recover:

```python
import torch

# Load the pruned model (must use weights_only=False for PyTorch 2.6+)
model = torch.load("outputs/resnet50_pruned_0.50.pt", weights_only=False)
model.train()

# Standard fine-tuning with a lower learning rate
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)

# ... your training loop here ...
```

---

## References

- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) - The underlying pruning library
- [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900) - The research paper behind the dependency graph algorithm
- [Torch-Pruning Wiki](https://github.com/VainF/Torch-Pruning/wiki) - Official documentation

---

## License

MIT License

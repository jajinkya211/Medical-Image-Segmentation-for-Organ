"""
Medical Image Segmentation Package.

A comprehensive PyTorch-based package for medical image segmentation
using U-Net and its variants (Attention U-Net, U-Net++).

Modules:
    models: Neural network architectures
    data: Data loading and preprocessing
    losses: Loss functions for segmentation
    metrics: Evaluation metrics
    training: Training utilities and trainers
    utils: Helper functions and visualization tools
"""

__version__ = "1.0.0"
__author__ = "Medical Segmentation Team"

from .config import Config, get_default_config, get_config_for_dataset

__all__ = [
    "Config",
    "get_default_config",
    "get_config_for_dataset",
]

"""
Loss functions for medical image segmentation.

This module contains specialized loss functions designed for segmentation tasks,
particularly for handling class imbalance common in medical imaging:
- Dice Loss: Optimizes overlap between prediction and ground truth
- Focal Loss: Focuses on hard examples
- Combined Loss: Combines multiple losses for better performance
"""

from .dice_loss import DiceLoss, MultiClassDiceLoss
from .focal_loss import FocalLoss, BinaryFocalLoss
from .combined_loss import CombinedLoss

__all__ = [
    "DiceLoss",
    "MultiClassDiceLoss",
    "FocalLoss",
    "BinaryFocalLoss",
    "CombinedLoss",
]

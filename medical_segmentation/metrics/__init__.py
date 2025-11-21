"""
Evaluation metrics for medical image segmentation.

This module contains comprehensive metrics for evaluating segmentation quality:
- Dice Coefficient (F1 Score)
- Intersection over Union (IoU/Jaccard)
- Sensitivity (Recall/True Positive Rate)
- Specificity (True Negative Rate)
- Precision (Positive Predictive Value)
- Hausdorff Distance (boundary accuracy)
"""

from .segmentation_metrics import (
    dice_coefficient,
    iou_score,
    sensitivity,
    specificity,
    precision,
    accuracy,
    hausdorff_distance,
    average_surface_distance,
    SegmentationMetrics,
)

__all__ = [
    "dice_coefficient",
    "iou_score",
    "sensitivity",
    "specificity",
    "precision",
    "accuracy",
    "hausdorff_distance",
    "average_surface_distance",
    "SegmentationMetrics",
]

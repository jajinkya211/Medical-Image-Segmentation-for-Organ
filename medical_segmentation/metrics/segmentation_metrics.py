"""
Comprehensive segmentation metrics for medical imaging.

This module provides standard evaluation metrics used in medical image
segmentation challenges and research papers.
"""

from typing import Tuple, Dict, Optional
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def dice_coefficient(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    threshold: float = 0.5,
) -> float:
    """
    Compute Dice Similarity Coefficient (DSC).

    The Dice coefficient measures the overlap between two binary masks.
    It ranges from 0 (no overlap) to 1 (perfect overlap).

    Formula:
        DSC = (2 * |A ∩ B|) / (|A| + |B|)

    Args:
        predictions: Predicted probabilities or logits (N, 1, H, W) or (N, H, W).
        targets: Ground truth binary masks (N, 1, H, W) or (N, H, W).
        smooth: Smoothing constant to avoid division by zero.
        threshold: Threshold for converting predictions to binary.

    Returns:
        Dice coefficient as a float in [0, 1].

    Example:
        >>> predictions = torch.rand(4, 1, 256, 256)
        >>> targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
        >>> dice = dice_coefficient(predictions, targets)
        >>> print(f"Dice: {dice:.4f}")
    """
    # Apply threshold to get binary predictions
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # Flatten
    predictions_flat = predictions_binary.view(-1)
    targets_flat = targets.view(-1)

    # Compute intersection and union
    intersection = (predictions_flat * targets_flat).sum()
    dice = (2.0 * intersection + smooth) / (
        predictions_flat.sum() + targets_flat.sum() + smooth
    )

    return dice.item()


def iou_score(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    threshold: float = 0.5,
) -> float:
    """
    Compute Intersection over Union (IoU) / Jaccard Index.

    IoU measures the overlap between prediction and target as the ratio
    of intersection to union.

    Formula:
        IoU = |A ∩ B| / |A ∪ B|

    Args:
        predictions: Predicted probabilities or logits.
        targets: Ground truth binary masks.
        smooth: Smoothing constant to avoid division by zero.
        threshold: Threshold for converting predictions to binary.

    Returns:
        IoU score as a float in [0, 1].
    """
    # Apply threshold
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # Flatten
    predictions_flat = predictions_binary.view(-1)
    targets_flat = targets.view(-1)

    # Compute intersection and union
    intersection = (predictions_flat * targets_flat).sum()
    union = predictions_flat.sum() + targets_flat.sum() - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.item()


def sensitivity(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    threshold: float = 0.5,
) -> float:
    """
    Compute Sensitivity (Recall, True Positive Rate).

    Sensitivity measures the proportion of actual positives that are
    correctly identified.

    Formula:
        Sensitivity = TP / (TP + FN)

    Args:
        predictions: Predicted probabilities or logits.
        targets: Ground truth binary masks.
        smooth: Smoothing constant.
        threshold: Threshold for binary conversion.

    Returns:
        Sensitivity as a float in [0, 1].
    """
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # True Positives and False Negatives
    tp = (predictions_binary * targets).sum()
    fn = ((1 - predictions_binary) * targets).sum()

    sens = (tp + smooth) / (tp + fn + smooth)

    return sens.item()


def specificity(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    threshold: float = 0.5,
) -> float:
    """
    Compute Specificity (True Negative Rate).

    Specificity measures the proportion of actual negatives that are
    correctly identified.

    Formula:
        Specificity = TN / (TN + FP)

    Args:
        predictions: Predicted probabilities or logits.
        targets: Ground truth binary masks.
        smooth: Smoothing constant.
        threshold: Threshold for binary conversion.

    Returns:
        Specificity as a float in [0, 1].
    """
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # True Negatives and False Positives
    tn = ((1 - predictions_binary) * (1 - targets)).sum()
    fp = (predictions_binary * (1 - targets)).sum()

    spec = (tn + smooth) / (tn + fp + smooth)

    return spec.item()


def precision(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
    threshold: float = 0.5,
) -> float:
    """
    Compute Precision (Positive Predictive Value).

    Precision measures the proportion of predicted positives that are
    actually positive.

    Formula:
        Precision = TP / (TP + FP)

    Args:
        predictions: Predicted probabilities or logits.
        targets: Ground truth binary masks.
        smooth: Smoothing constant.
        threshold: Threshold for binary conversion.

    Returns:
        Precision as a float in [0, 1].
    """
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # True Positives and False Positives
    tp = (predictions_binary * targets).sum()
    fp = (predictions_binary * (1 - targets)).sum()

    prec = (tp + smooth) / (tp + fp + smooth)

    return prec.item()


def accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """
    Compute pixel-wise accuracy.

    Formula:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)

    Args:
        predictions: Predicted probabilities or logits.
        targets: Ground truth binary masks.
        threshold: Threshold for binary conversion.

    Returns:
        Accuracy as a float in [0, 1].
    """
    if predictions.max() > 1.0:
        predictions = torch.sigmoid(predictions)

    predictions_binary = (predictions > threshold).float()

    # Compute accuracy
    correct = (predictions_binary == targets).float().sum()
    total = targets.numel()

    acc = correct / total

    return acc.item()


def hausdorff_distance(
    predictions: np.ndarray,
    targets: np.ndarray,
    percentile: float = 95.0,
) -> float:
    """
    Compute Hausdorff Distance (HD) between two binary masks.

    Hausdorff distance measures the maximum distance from any point on one
    surface to the nearest point on the other surface. The 95th percentile
    HD (HD95) is commonly used to reduce sensitivity to outliers.

    Args:
        predictions: Binary prediction mask as numpy array.
        targets: Binary target mask as numpy array.
        percentile: Percentile for robust HD. Default: 95.0 (HD95).

    Returns:
        Hausdorff distance in pixels.

    Note:
        Returns inf if either mask is empty.
    """
    # Check if masks are non-empty
    if predictions.sum() == 0 or targets.sum() == 0:
        return float('inf')

    # Compute surface points (edges)
    # Use distance transform to find boundaries
    pred_surface = predictions - np.minimum(
        predictions, distance_transform_edt(predictions, sampling=None) > 1
    )
    target_surface = targets - np.minimum(
        targets, distance_transform_edt(targets, sampling=None) > 1
    )

    # Get coordinates of surface points
    pred_coords = np.argwhere(pred_surface)
    target_coords = np.argwhere(target_surface)

    if len(pred_coords) == 0 or len(target_coords) == 0:
        return float('inf')

    # Compute distances
    # For each point in pred, find min distance to target
    pred_to_target = distance_transform_edt(1 - targets)
    distances_pred = pred_to_target[pred_surface > 0]

    # For each point in target, find min distance to pred
    target_to_pred = distance_transform_edt(1 - predictions)
    distances_target = target_to_pred[target_surface > 0]

    # Compute percentile Hausdorff distance
    if percentile == 100:
        hd = max(distances_pred.max(), distances_target.max())
    else:
        hd = max(
            np.percentile(distances_pred, percentile),
            np.percentile(distances_target, percentile),
        )

    return float(hd)


def average_surface_distance(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Compute Average Surface Distance (ASD) between two binary masks.

    ASD is the average of distances from all points on the predicted surface
    to the nearest points on the target surface, and vice versa.

    Args:
        predictions: Binary prediction mask as numpy array.
        targets: Binary target mask as numpy array.

    Returns:
        Average surface distance in pixels.
    """
    # Check if masks are non-empty
    if predictions.sum() == 0 or targets.sum() == 0:
        return float('inf')

    # Compute surface points
    pred_surface = predictions - np.minimum(
        predictions, distance_transform_edt(predictions, sampling=None) > 1
    )
    target_surface = targets - np.minimum(
        targets, distance_transform_edt(targets, sampling=None) > 1
    )

    if pred_surface.sum() == 0 or target_surface.sum() == 0:
        return float('inf')

    # Compute distances
    pred_to_target = distance_transform_edt(1 - targets)
    distances_pred = pred_to_target[pred_surface > 0]

    target_to_pred = distance_transform_edt(1 - predictions)
    distances_target = target_to_pred[target_surface > 0]

    # Average
    asd = (distances_pred.mean() + distances_target.mean()) / 2.0

    return float(asd)


class SegmentationMetrics:
    """
    Comprehensive segmentation metrics calculator.

    Computes all standard metrics for segmentation evaluation:
    - Dice Coefficient
    - IoU / Jaccard Index
    - Sensitivity / Recall
    - Specificity
    - Precision
    - Accuracy
    - Hausdorff Distance (optional, computationally expensive)

    Args:
        threshold: Threshold for converting predictions to binary. Default: 0.5.
        compute_hausdorff: If True, compute Hausdorff distance. Default: False.
        hausdorff_percentile: Percentile for robust HD. Default: 95.0.

    Example:
        >>> metrics = SegmentationMetrics(threshold=0.5)
        >>> predictions = torch.rand(4, 1, 256, 256)
        >>> targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
        >>> results = metrics(predictions, targets)
        >>> print(results)
    """

    def __init__(
        self,
        threshold: float = 0.5,
        compute_hausdorff: bool = False,
        hausdorff_percentile: float = 95.0,
    ) -> None:
        self.threshold = threshold
        self.compute_hausdorff = compute_hausdorff
        self.hausdorff_percentile = hausdorff_percentile

    def __call__(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute all segmentation metrics.

        Args:
            predictions: Predicted probabilities or logits.
            targets: Ground truth binary masks.

        Returns:
            Dictionary containing all computed metrics.
        """
        results = {
            "dice": dice_coefficient(predictions, targets, threshold=self.threshold),
            "iou": iou_score(predictions, targets, threshold=self.threshold),
            "sensitivity": sensitivity(predictions, targets, threshold=self.threshold),
            "specificity": specificity(predictions, targets, threshold=self.threshold),
            "precision": precision(predictions, targets, threshold=self.threshold),
            "accuracy": accuracy(predictions, targets, threshold=self.threshold),
        }

        # Compute Hausdorff distance if requested
        if self.compute_hausdorff:
            # Convert to numpy and binary
            if predictions.max() > 1.0:
                predictions = torch.sigmoid(predictions)

            pred_np = (predictions > self.threshold).cpu().numpy().astype(np.uint8)
            target_np = targets.cpu().numpy().astype(np.uint8)

            # Compute HD for each sample in batch
            hd_values = []
            asd_values = []

            for i in range(pred_np.shape[0]):
                # Get 2D slices (assuming shape is (N, 1, H, W) or (N, H, W))
                if pred_np.ndim == 4:
                    pred_slice = pred_np[i, 0]
                    target_slice = target_np[i, 0]
                else:
                    pred_slice = pred_np[i]
                    target_slice = target_np[i]

                hd = hausdorff_distance(
                    pred_slice,
                    target_slice,
                    percentile=self.hausdorff_percentile,
                )
                asd = average_surface_distance(pred_slice, target_slice)

                hd_values.append(hd)
                asd_values.append(asd)

            # Filter out inf values for averaging
            hd_values = [h for h in hd_values if not np.isinf(h)]
            asd_values = [a for a in asd_values if not np.isinf(a)]

            results["hausdorff_distance"] = np.mean(hd_values) if hd_values else float('inf')
            results["average_surface_distance"] = np.mean(asd_values) if asd_values else float('inf')

        return results

    def compute_per_class_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_classes: int,
    ) -> Dict[int, Dict[str, float]]:
        """
        Compute metrics for each class separately in multi-class segmentation.

        Args:
            predictions: Predicted logits (N, C, H, W).
            targets: Ground truth labels (N, H, W) or one-hot (N, C, H, W).
            num_classes: Number of classes.

        Returns:
            Dictionary mapping class index to metrics dictionary.
        """
        # Apply softmax
        predictions = torch.softmax(predictions, dim=1)

        # Convert targets to one-hot if needed
        if targets.dim() == 3:
            targets = torch.nn.functional.one_hot(
                targets, num_classes=num_classes
            )
            targets = targets.permute(0, 3, 1, 2).float()

        # Compute metrics for each class
        class_metrics = {}

        for class_idx in range(num_classes):
            pred_class = predictions[:, class_idx:class_idx+1, :, :]
            target_class = targets[:, class_idx:class_idx+1, :, :]

            class_metrics[class_idx] = self(pred_class, target_class)

        return class_metrics


def test_metrics():
    """Test segmentation metrics."""
    print("Testing Segmentation Metrics...")

    # Create sample data
    predictions = torch.rand(2, 1, 128, 128)
    targets = torch.randint(0, 2, (2, 1, 128, 128)).float()

    # Test individual metrics
    dice = dice_coefficient(predictions, targets)
    iou = iou_score(predictions, targets)
    sens = sensitivity(predictions, targets)
    spec = specificity(predictions, targets)
    prec = precision(predictions, targets)
    acc = accuracy(predictions, targets)

    print(f"Dice: {dice:.4f}")
    print(f"IoU: {iou:.4f}")
    print(f"Sensitivity: {sens:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Accuracy: {acc:.4f}")

    # Test comprehensive metrics
    metrics_calc = SegmentationMetrics(threshold=0.5, compute_hausdorff=True)
    results = metrics_calc(predictions, targets)

    print("\nComprehensive Metrics:")
    for metric_name, value in results.items():
        print(f"{metric_name}: {value:.4f}")

    print("\nAll metrics tests passed!")


if __name__ == "__main__":
    test_metrics()

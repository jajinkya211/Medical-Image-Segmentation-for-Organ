"""
Dice Loss for segmentation tasks.

The Dice coefficient is a popular metric for segmentation that measures
the overlap between prediction and ground truth. Dice Loss is defined as
1 - Dice coefficient, making it suitable for gradient-based optimization.

Dice Loss is particularly effective for:
- Handling class imbalance (common in medical imaging)
- Directly optimizing the evaluation metric (Dice score)
- Focusing on overlap rather than pixel-wise accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.

    The Dice coefficient (also called F1 score or Sørensen-Dice coefficient)
    measures the overlap between two binary masks:

        Dice = (2 * |A ∩ B|) / (|A| + |B|)

    Dice Loss is defined as:

        Loss = 1 - Dice

    Args:
        smooth: Smoothing constant to avoid division by zero and stabilize training.
                Typical values: 1e-5 to 1.0. Higher values lead to smoother gradients.
        apply_sigmoid: If True, apply sigmoid to predictions before computing loss.
                      Set to False if predictions are already in [0, 1] range.

    Shape:
        - Input predictions: (N, 1, H, W) or (N, H, W)
        - Input targets: (N, 1, H, W) or (N, H, W), values in {0, 1}
        - Output: scalar

    Example:
        >>> criterion = DiceLoss(smooth=1.0)
        >>> predictions = torch.randn(4, 1, 256, 256)  # Raw logits
        >>> targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
        >>> loss = criterion(predictions, targets)
    """

    def __init__(self, smooth: float = 1.0, apply_sigmoid: bool = True) -> None:
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.apply_sigmoid = apply_sigmoid

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice Loss.

        Args:
            predictions: Predicted segmentation masks (raw logits or probabilities).
            targets: Ground truth binary masks.

        Returns:
            Scalar Dice Loss value.
        """
        # Apply sigmoid if needed
        if self.apply_sigmoid:
            predictions = torch.sigmoid(predictions)

        # Flatten tensors
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # Compute intersection and union
        intersection = (predictions * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )

        # Return loss
        return 1.0 - dice


class MultiClassDiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.

    Computes Dice Loss for each class separately and averages them.
    This is useful for multi-organ segmentation or multi-label tasks.

    Args:
        num_classes: Number of classes (including background).
        smooth: Smoothing constant to avoid division by zero.
        apply_softmax: If True, apply softmax to predictions before computing loss.
        class_weights: Optional weights for each class. Shape: (num_classes,).
        ignore_background: If True, exclude background (class 0) from loss calculation.

    Shape:
        - Input predictions: (N, C, H, W) where C = num_classes
        - Input targets: (N, H, W) with values in {0, 1, ..., C-1}
                        or (N, C, H, W) one-hot encoded
        - Output: scalar

    Example:
        >>> criterion = MultiClassDiceLoss(num_classes=3, ignore_background=True)
        >>> predictions = torch.randn(4, 3, 256, 256)
        >>> targets = torch.randint(0, 3, (4, 256, 256))
        >>> loss = criterion(predictions, targets)
    """

    def __init__(
        self,
        num_classes: int,
        smooth: float = 1.0,
        apply_softmax: bool = True,
        class_weights: torch.Tensor = None,
        ignore_background: bool = False,
    ) -> None:
        super(MultiClassDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.apply_softmax = apply_softmax
        self.class_weights = class_weights
        self.ignore_background = ignore_background

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-class Dice Loss.

        Args:
            predictions: Predicted segmentation logits (N, C, H, W).
            targets: Ground truth labels (N, H, W) or one-hot (N, C, H, W).

        Returns:
            Scalar Dice Loss averaged over classes.
        """
        # Apply softmax if needed
        if self.apply_softmax:
            predictions = F.softmax(predictions, dim=1)

        # Convert targets to one-hot if needed
        if targets.dim() == 3:
            # Targets shape: (N, H, W)
            targets = F.one_hot(targets, num_classes=self.num_classes)  # (N, H, W, C)
            targets = targets.permute(0, 3, 1, 2).float()  # (N, C, H, W)

        # Determine which classes to compute loss for
        start_class = 1 if self.ignore_background else 0

        # Compute Dice Loss for each class
        dice_losses = []
        for class_idx in range(start_class, self.num_classes):
            pred_class = predictions[:, class_idx, :, :]
            target_class = targets[:, class_idx, :, :]

            # Flatten
            pred_flat = pred_class.contiguous().view(-1)
            target_flat = target_class.contiguous().view(-1)

            # Compute Dice
            intersection = (pred_flat * target_flat).sum()
            dice = (2.0 * intersection + self.smooth) / (
                pred_flat.sum() + target_flat.sum() + self.smooth
            )

            dice_loss = 1.0 - dice

            # Apply class weight if provided
            if self.class_weights is not None:
                dice_loss = dice_loss * self.class_weights[class_idx]

            dice_losses.append(dice_loss)

        # Average over classes
        return torch.stack(dice_losses).mean()


class GeneralizedDiceLoss(nn.Module):
    """
    Generalized Dice Loss for handling class imbalance.

    Paper: "Generalised Dice overlap as a deep learning loss function for
           highly unbalanced segmentations"
    Authors: Sudre et al., 2017

    This variant weights each class by the inverse of the squared volume,
    making it more robust to class imbalance.

    Args:
        num_classes: Number of classes.
        smooth: Smoothing constant.
        apply_softmax: If True, apply softmax to predictions.

    Shape:
        - Input predictions: (N, C, H, W)
        - Input targets: (N, H, W) or (N, C, H, W)
        - Output: scalar
    """

    def __init__(
        self,
        num_classes: int,
        smooth: float = 1.0,
        apply_softmax: bool = True,
    ) -> None:
        super(GeneralizedDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.apply_softmax = apply_softmax

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Generalized Dice Loss.

        Args:
            predictions: Predicted segmentation logits (N, C, H, W).
            targets: Ground truth labels (N, H, W) or one-hot (N, C, H, W).

        Returns:
            Scalar Generalized Dice Loss.
        """
        # Apply softmax if needed
        if self.apply_softmax:
            predictions = F.softmax(predictions, dim=1)

        # Convert targets to one-hot if needed
        if targets.dim() == 3:
            targets = F.one_hot(targets, num_classes=self.num_classes)
            targets = targets.permute(0, 3, 1, 2).float()

        # Flatten spatial dimensions
        predictions = predictions.view(predictions.size(0), predictions.size(1), -1)
        targets = targets.view(targets.size(0), targets.size(1), -1)

        # Compute weights (inverse of squared class frequency)
        weights = 1.0 / (torch.sum(targets, dim=2) ** 2 + self.smooth)

        # Compute intersection and union for each class
        intersection = torch.sum(predictions * targets, dim=2)
        union = torch.sum(predictions + targets, dim=2)

        # Weighted Dice
        dice = (2.0 * torch.sum(weights * intersection, dim=1) + self.smooth) / (
            torch.sum(weights * union, dim=1) + self.smooth
        )

        # Average over batch
        return 1.0 - dice.mean()


def test_dice_loss():
    """Test Dice Loss implementations."""
    print("Testing Dice Loss...")

    # Binary Dice Loss
    criterion = DiceLoss(smooth=1.0)
    predictions = torch.randn(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
    loss = criterion(predictions, targets)
    print(f"Binary Dice Loss: {loss.item():.4f}")

    # Multi-class Dice Loss
    criterion_mc = MultiClassDiceLoss(num_classes=3)
    predictions_mc = torch.randn(4, 3, 256, 256)
    targets_mc = torch.randint(0, 3, (4, 256, 256))
    loss_mc = criterion_mc(predictions_mc, targets_mc)
    print(f"Multi-class Dice Loss: {loss_mc.item():.4f}")

    # Generalized Dice Loss
    criterion_gd = GeneralizedDiceLoss(num_classes=3)
    loss_gd = criterion_gd(predictions_mc, targets_mc)
    print(f"Generalized Dice Loss: {loss_gd.item():.4f}")

    print("All Dice Loss tests passed!")


if __name__ == "__main__":
    test_dice_loss()

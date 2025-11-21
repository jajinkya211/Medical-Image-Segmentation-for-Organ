"""
Combined loss functions for segmentation.

Combining multiple loss functions often yields better results than using
a single loss. Common combinations:
- Dice + Focal: Dice for overlap, Focal for hard examples
- Dice + BCE: Dice for regions, BCE for boundaries
- Dice + Tversky: For fine-tuning FP/FN trade-off
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dice_loss import DiceLoss, MultiClassDiceLoss
from .focal_loss import BinaryFocalLoss, FocalLoss


class CombinedLoss(nn.Module):
    """
    Combined Dice and Focal Loss for binary segmentation.

    Combines the benefits of both losses:
    - Dice Loss: Optimizes overlap between prediction and target
    - Focal Loss: Focuses on hard, misclassified pixels

    This combination typically outperforms either loss alone, especially
    for medical image segmentation with class imbalance.

    Args:
        dice_weight: Weight for Dice Loss. Default: 0.5.
        focal_weight: Weight for Focal Loss. Default: 0.5.
        dice_smooth: Smoothing constant for Dice Loss. Default: 1.0.
        focal_alpha: Alpha parameter for Focal Loss. Default: 0.25.
        focal_gamma: Gamma parameter for Focal Loss. Default: 2.0.

    Shape:
        - Input predictions: (N, 1, H, W)
        - Input targets: (N, 1, H, W)
        - Output: scalar

    Example:
        >>> criterion = CombinedLoss(dice_weight=0.5, focal_weight=0.5)
        >>> predictions = torch.randn(4, 1, 256, 256)
        >>> targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
        >>> loss = criterion(predictions, targets)
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        dice_smooth: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super(CombinedLoss, self).__init__()

        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.dice_loss = DiceLoss(smooth=dice_smooth, apply_sigmoid=True)
        self.focal_loss = BinaryFocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined Dice and Focal Loss.

        Args:
            predictions: Predicted logits (N, 1, H, W).
            targets: Ground truth binary masks (N, 1, H, W).

        Returns:
            Weighted combination of Dice and Focal losses.
        """
        dice = self.dice_loss(predictions, targets)
        focal = self.focal_loss(predictions, targets)

        combined = self.dice_weight * dice + self.focal_weight * focal

        return combined


class MultiClassCombinedLoss(nn.Module):
    """
    Combined Dice and Focal Loss for multi-class segmentation.

    Args:
        num_classes: Number of classes.
        dice_weight: Weight for Dice Loss. Default: 0.5.
        focal_weight: Weight for Focal Loss. Default: 0.5.
        dice_smooth: Smoothing constant for Dice Loss. Default: 1.0.
        focal_alpha: Alpha parameter for Focal Loss. Can be tensor of shape (num_classes,).
        focal_gamma: Gamma parameter for Focal Loss. Default: 2.0.
        ignore_background: If True, ignore background in Dice Loss. Default: False.

    Shape:
        - Input predictions: (N, C, H, W)
        - Input targets: (N, H, W)
        - Output: scalar
    """

    def __init__(
        self,
        num_classes: int,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        dice_smooth: float = 1.0,
        focal_alpha: torch.Tensor = None,
        focal_gamma: float = 2.0,
        ignore_background: bool = False,
    ) -> None:
        super(MultiClassCombinedLoss, self).__init__()

        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.dice_loss = MultiClassDiceLoss(
            num_classes=num_classes,
            smooth=dice_smooth,
            apply_softmax=True,
            ignore_background=ignore_background,
        )
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined multi-class Dice and Focal Loss.

        Args:
            predictions: Predicted logits (N, C, H, W).
            targets: Ground truth labels (N, H, W).

        Returns:
            Weighted combination of Dice and Focal losses.
        """
        dice = self.dice_loss(predictions, targets)
        focal = self.focal_loss(predictions, targets)

        combined = self.dice_weight * dice + self.focal_weight * focal

        return combined


class DiceBCELoss(nn.Module):
    """
    Combined Dice and Binary Cross-Entropy Loss.

    BCE Loss is good for learning boundaries and per-pixel classification,
    while Dice Loss focuses on region overlap. Combining them can improve
    both boundary delineation and overall segmentation quality.

    Args:
        dice_weight: Weight for Dice Loss. Default: 0.5.
        bce_weight: Weight for BCE Loss. Default: 0.5.
        dice_smooth: Smoothing constant for Dice Loss. Default: 1.0.

    Shape:
        - Input predictions: (N, 1, H, W)
        - Input targets: (N, 1, H, W)
        - Output: scalar
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        dice_smooth: float = 1.0,
    ) -> None:
        super(DiceBCELoss, self).__init__()

        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

        self.dice_loss = DiceLoss(smooth=dice_smooth, apply_sigmoid=True)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined Dice and BCE Loss.

        Args:
            predictions: Predicted logits (N, 1, H, W).
            targets: Ground truth binary masks (N, 1, H, W).

        Returns:
            Weighted combination of Dice and BCE losses.
        """
        dice = self.dice_loss(predictions, targets)
        bce = self.bce_loss(predictions, targets)

        combined = self.dice_weight * dice + self.bce_weight * bce

        return combined


class IoULoss(nn.Module):
    """
    Intersection over Union (IoU) Loss.

    IoU Loss directly optimizes the IoU metric (also known as Jaccard index).
    Similar to Dice Loss but with different mathematical formulation.

    Formula:
        IoU = |A ∩ B| / |A ∪ B|
        Loss = 1 - IoU

    Args:
        smooth: Smoothing constant. Default: 1.0.
        apply_sigmoid: If True, apply sigmoid to predictions. Default: True.

    Shape:
        - Input predictions: (N, 1, H, W)
        - Input targets: (N, 1, H, W)
        - Output: scalar
    """

    def __init__(self, smooth: float = 1.0, apply_sigmoid: bool = True) -> None:
        super(IoULoss, self).__init__()
        self.smooth = smooth
        self.apply_sigmoid = apply_sigmoid

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute IoU Loss.

        Args:
            predictions: Predicted logits or probabilities.
            targets: Ground truth binary masks.

        Returns:
            IoU Loss value.
        """
        if self.apply_sigmoid:
            predictions = torch.sigmoid(predictions)

        # Flatten
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # Compute intersection and union
        intersection = (predictions * targets).sum()
        union = predictions.sum() + targets.sum() - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)

        return 1.0 - iou


class BoundaryLoss(nn.Module):
    """
    Boundary Loss for improving boundary segmentation.

    Paper: "Boundary loss for highly unbalanced segmentation"
    Authors: Kervadec et al., 2019

    This loss focuses on boundary pixels to improve boundary delineation,
    which is critical in medical imaging.

    Args:
        apply_sigmoid: If True, apply sigmoid to predictions. Default: True.

    Shape:
        - Input predictions: (N, 1, H, W)
        - Input targets: (N, 1, H, W)
        - Output: scalar
    """

    def __init__(self, apply_sigmoid: bool = True) -> None:
        super(BoundaryLoss, self).__init__()
        self.apply_sigmoid = apply_sigmoid

    def compute_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute boundary of a binary mask using morphological operations.

        Args:
            mask: Binary mask (N, 1, H, W).

        Returns:
            Boundary mask (N, 1, H, W).
        """
        # Simple boundary extraction using gradient
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        kernel_x = kernel_x.view(1, 1, 3, 3).to(mask.device)
        kernel_y = kernel_y.view(1, 1, 3, 3).to(mask.device)

        grad_x = F.conv2d(mask, kernel_x, padding=1)
        grad_y = F.conv2d(mask, kernel_y, padding=1)

        boundary = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        boundary = (boundary > 0.1).float()

        return boundary

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Boundary Loss.

        Args:
            predictions: Predicted logits or probabilities.
            targets: Ground truth binary masks.

        Returns:
            Boundary Loss value.
        """
        if self.apply_sigmoid:
            predictions = torch.sigmoid(predictions)

        # Compute boundary of target
        boundary = self.compute_boundary(targets)

        # Compute weighted BCE on boundary pixels
        loss = F.binary_cross_entropy(
            predictions, targets, reduction="none"
        )

        # Weight by boundary
        boundary_loss = (loss * boundary).sum() / (boundary.sum() + 1e-8)

        return boundary_loss


def test_combined_losses():
    """Test combined loss implementations."""
    print("Testing Combined Losses...")

    # Combined Dice + Focal
    criterion1 = CombinedLoss(dice_weight=0.5, focal_weight=0.5)
    predictions = torch.randn(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
    loss1 = criterion1(predictions, targets)
    print(f"Combined Dice + Focal Loss: {loss1.item():.4f}")

    # Dice + BCE
    criterion2 = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
    loss2 = criterion2(predictions, targets)
    print(f"Dice + BCE Loss: {loss2.item():.4f}")

    # IoU Loss
    criterion3 = IoULoss(smooth=1.0)
    loss3 = criterion3(predictions, targets)
    print(f"IoU Loss: {loss3.item():.4f}")

    # Boundary Loss
    criterion4 = BoundaryLoss()
    loss4 = criterion4(predictions, targets)
    print(f"Boundary Loss: {loss4.item():.4f}")

    # Multi-class Combined
    criterion5 = MultiClassCombinedLoss(num_classes=3)
    predictions_mc = torch.randn(4, 3, 256, 256)
    targets_mc = torch.randint(0, 3, (4, 256, 256))
    loss5 = criterion5(predictions_mc, targets_mc)
    print(f"Multi-class Combined Loss: {loss5.item():.4f}")

    print("All Combined Loss tests passed!")


if __name__ == "__main__":
    test_combined_losses()

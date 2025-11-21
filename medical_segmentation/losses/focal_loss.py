"""
Focal Loss for segmentation tasks.

Focal Loss addresses class imbalance by down-weighting easy examples and
focusing on hard, misclassified examples. This is particularly useful
when there's severe class imbalance (e.g., small tumors in large images).

Paper: "Focal Loss for Dense Object Detection"
Authors: Lin et al., 2017
URL: https://arxiv.org/abs/1708.02002
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """
    Focal Loss for binary segmentation.

    Focal Loss is designed to address class imbalance by down-weighting
    easy examples and focusing training on hard negatives.

    Formula:
        FL(p_t) = -α * (1 - p_t)^γ * log(p_t)

    where:
        - p_t = p if y = 1, else 1 - p
        - α: balancing factor for class imbalance
        - γ: focusing parameter (higher = more focus on hard examples)

    Args:
        alpha: Balancing factor in range [0, 1]. For class imbalance,
               set α = 1 / (1 + imbalance_ratio). Default: 0.25.
        gamma: Focusing parameter γ >= 0. Common values: 2.0.
               γ = 0 reduces to standard cross-entropy.
               Higher γ down-weights easy examples more.
        reduction: Specifies reduction to apply to output:
                   'none' | 'mean' | 'sum'. Default: 'mean'.

    Shape:
        - Input predictions: (N, 1, H, W) or (N, H, W)
        - Input targets: (N, 1, H, W) or (N, H, W), values in {0, 1}
        - Output: scalar if reduction='mean'/'sum', else (N, H, W)

    Example:
        >>> criterion = BinaryFocalLoss(alpha=0.25, gamma=2.0)
        >>> predictions = torch.randn(4, 1, 256, 256)  # Raw logits
        >>> targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
        >>> loss = criterion(predictions, targets)
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Binary Focal Loss.

        Args:
            predictions: Predicted logits (before sigmoid).
            targets: Ground truth binary masks.

        Returns:
            Focal Loss value.
        """
        # Compute binary cross-entropy with logits
        bce_loss = F.binary_cross_entropy_with_logits(
            predictions, targets, reduction="none"
        )

        # Get probabilities
        probs = torch.sigmoid(predictions)

        # Compute p_t
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # Compute alpha_t
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Compute focal weight
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        # Compute focal loss
        focal_loss = focal_weight * bce_loss

        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class segmentation.

    Extends Focal Loss to multi-class setting using cross-entropy.

    Formula:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Args:
        alpha: Class weights as tensor of shape (num_classes,) or scalar.
               If None, no class weighting is applied.
        gamma: Focusing parameter. Default: 2.0.
        reduction: 'none' | 'mean' | 'sum'. Default: 'mean'.
        ignore_index: Specifies a target value that is ignored. Default: -100.

    Shape:
        - Input predictions: (N, C, H, W) where C = num_classes
        - Input targets: (N, H, W) with values in {0, ..., C-1}
        - Output: scalar if reduction='mean'/'sum', else (N, H, W)

    Example:
        >>> alpha = torch.tensor([0.5, 1.0, 2.0])  # Weight classes differently
        >>> criterion = FocalLoss(alpha=alpha, gamma=2.0)
        >>> predictions = torch.randn(4, 3, 256, 256)
        >>> targets = torch.randint(0, 3, (4, 256, 256))
        >>> loss = criterion(predictions, targets)
    """

    def __init__(
        self,
        alpha: torch.Tensor = None,
        gamma: float = 2.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute multi-class Focal Loss.

        Args:
            predictions: Predicted logits (N, C, H, W).
            targets: Ground truth labels (N, H, W).

        Returns:
            Focal Loss value.
        """
        # Compute cross-entropy
        ce_loss = F.cross_entropy(
            predictions,
            targets,
            reduction="none",
            ignore_index=self.ignore_index,
        )

        # Get probabilities
        probs = F.softmax(predictions, dim=1)

        # Gather probabilities for target class
        # Create index tensor for gathering
        targets_one_hot = F.one_hot(
            targets.clamp(0),  # Clamp to handle ignore_index
            num_classes=predictions.size(1),
        )
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        # Get p_t (probability of true class)
        p_t = (probs * targets_one_hot).sum(dim=1)

        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma

        # Apply class weights if provided
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                # Gather alpha for each sample
                alpha = self.alpha.to(predictions.device)
                alpha_t = alpha[targets.clamp(0)]

            focal_weight = focal_weight * alpha_t

        # Compute focal loss
        focal_loss = focal_weight * ce_loss

        # Handle ignore_index
        if self.ignore_index >= 0:
            mask = targets != self.ignore_index
            focal_loss = focal_loss * mask

        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss for segmentation with severe class imbalance.

    Paper: "Focal Tversky loss function for image segmentation using 3D FCDN"
    Authors: Abraham & Khan, 2019

    Tversky index is a generalization of Dice coefficient that allows
    weighting of false positives and false negatives differently.

    Args:
        alpha: Weight for false positives. Default: 0.5.
        beta: Weight for false negatives. Default: 0.5.
               alpha = beta = 0.5 gives Dice coefficient.
        gamma: Focal parameter to focus on hard examples. Default: 1.0.
        smooth: Smoothing constant. Default: 1.0.

    Shape:
        - Input predictions: (N, 1, H, W) or (N, H, W)
        - Input targets: (N, 1, H, W) or (N, H, W)
        - Output: scalar
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        gamma: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Focal Tversky Loss.

        Args:
            predictions: Predicted probabilities (after sigmoid).
            targets: Ground truth binary masks.

        Returns:
            Focal Tversky Loss value.
        """
        # Apply sigmoid if needed
        if predictions.min() < 0 or predictions.max() > 1:
            predictions = torch.sigmoid(predictions)

        # Flatten
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        # True Positives, False Positives, False Negatives
        tp = (predictions * targets).sum()
        fp = ((1 - targets) * predictions).sum()
        fn = (targets * (1 - predictions)).sum()

        # Tversky index
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )

        # Focal Tversky Loss
        focal_tversky_loss = (1 - tversky) ** self.gamma

        return focal_tversky_loss


def test_focal_loss():
    """Test Focal Loss implementations."""
    print("Testing Focal Loss...")

    # Binary Focal Loss
    criterion_binary = BinaryFocalLoss(alpha=0.25, gamma=2.0)
    predictions = torch.randn(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
    loss = criterion_binary(predictions, targets)
    print(f"Binary Focal Loss: {loss.item():.4f}")

    # Multi-class Focal Loss
    criterion_multi = FocalLoss(gamma=2.0)
    predictions_mc = torch.randn(4, 3, 256, 256)
    targets_mc = torch.randint(0, 3, (4, 256, 256))
    loss_mc = criterion_multi(predictions_mc, targets_mc)
    print(f"Multi-class Focal Loss: {loss_mc.item():.4f}")

    # Focal Tversky Loss
    criterion_ft = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=1.5)
    predictions_sigmoid = torch.sigmoid(torch.randn(4, 1, 256, 256))
    loss_ft = criterion_ft(predictions_sigmoid, targets)
    print(f"Focal Tversky Loss: {loss_ft.item():.4f}")

    print("All Focal Loss tests passed!")


if __name__ == "__main__":
    test_focal_loss()

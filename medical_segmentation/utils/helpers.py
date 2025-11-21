"""
Helper utilities for medical image segmentation.

This module provides utility functions for:
- Reproducibility (seeding)
- Model checkpointing
- Early stopping
- Parameter counting
"""

from typing import Dict, Optional, Any
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
        deterministic: If True, ensure deterministic behavior (may reduce performance).

    Example:
        >>> set_seed(42)
        >>> # Now all random operations will be reproducible
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    print(f"Random seed set to {seed}")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    **kwargs,
) -> None:
    """
    Save model checkpoint.

    Args:
        model: PyTorch model to save.
        optimizer: Optimizer state to save.
        epoch: Current epoch number.
        metrics: Dictionary of metrics to save.
        save_path: Path to save the checkpoint.
        scheduler: Optional learning rate scheduler.
        **kwargs: Additional items to save in checkpoint.

    Example:
        >>> save_checkpoint(
        ...     model, optimizer, epoch=10,
        ...     metrics={'dice': 0.85, 'loss': 0.15},
        ...     save_path='checkpoints/model_epoch10.pth'
        ... )
    """
    # Create directory if it doesn't exist
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    # Add any additional items
    checkpoint.update(kwargs)

    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = 'cuda',
) -> Dict[str, Any]:
    """
    Load model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file.
        model: PyTorch model to load weights into.
        optimizer: Optional optimizer to load state into.
        scheduler: Optional scheduler to load state into.
        device: Device to load the model to.

    Returns:
        Dictionary containing checkpoint information (epoch, metrics, etc.).

    Example:
        >>> checkpoint_info = load_checkpoint(
        ...     'checkpoints/best_model.pth',
        ...     model, optimizer
        ... )
        >>> print(f"Loaded model from epoch {checkpoint_info['epoch']}")
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Load scheduler state if provided
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Metrics: {checkpoint.get('metrics', {})}")

    return checkpoint


def count_parameters(model: nn.Module) -> int:
    """
    Count total number of trainable parameters in a model.

    Args:
        model: PyTorch model.

    Returns:
        Total number of trainable parameters.

    Example:
        >>> from medical_segmentation.models import UNet
        >>> model = UNet()
        >>> num_params = count_parameters(model)
        >>> print(f"Model has {num_params:,} parameters")
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.

    Args:
        patience: Number of epochs to wait for improvement.
        min_delta: Minimum change to qualify as improvement.
        mode: 'min' for loss (lower is better) or 'max' for metrics (higher is better).
        verbose: If True, print messages.

    Example:
        >>> early_stopping = EarlyStopping(patience=10, mode='max')
        >>> for epoch in range(100):
        ...     val_metric = train_epoch()
        ...     if early_stopping(val_metric):
        ...         print("Early stopping triggered")
        ...         break
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'max',
        verbose: bool = True,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode not in ['min', 'max']:
            raise ValueError("mode must be 'min' or 'max'")

    def __call__(self, metric: float) -> bool:
        """
        Check if training should stop.

        Args:
            metric: Current validation metric.

        Returns:
            True if training should stop, False otherwise.
        """
        score = metric if self.mode == 'max' else -metric

        if self.best_score is None:
            self.best_score = score
            return False

        if score > self.best_score + self.min_delta:
            # Improvement
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f"Validation metric improved to {metric:.4f}")
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(
                    f"No improvement for {self.counter} epoch(s). "
                    f"Best: {self.best_score:.4f}"
                )

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered after {self.counter} epochs")
                return True

        return False

    def reset(self) -> None:
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class AverageMeter:
    """
    Computes and stores the average and current value.

    Useful for tracking metrics during training.

    Example:
        >>> loss_meter = AverageMeter()
        >>> for batch in dataloader:
        ...     loss = compute_loss(batch)
        ...     loss_meter.update(loss.item(), batch_size)
        >>> print(f"Average loss: {loss_meter.avg:.4f}")
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        """
        Update statistics.

        Args:
            val: Value to add.
            n: Number of samples (for weighted average).
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


class MetricsTracker:
    """
    Track multiple metrics over epochs.

    Example:
        >>> tracker = MetricsTracker()
        >>> tracker.update({'loss': 0.5, 'dice': 0.8}, epoch=1)
        >>> tracker.update({'loss': 0.4, 'dice': 0.85}, epoch=2)
        >>> history = tracker.get_history()
    """

    def __init__(self) -> None:
        self.history: Dict[str, list] = {}

    def update(self, metrics: Dict[str, float], epoch: Optional[int] = None) -> None:
        """
        Update metrics for current epoch.

        Args:
            metrics: Dictionary of metric names to values.
            epoch: Optional epoch number (for logging).
        """
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)

    def get_history(self) -> Dict[str, list]:
        """Get complete history of all metrics."""
        return self.history

    def get_latest(self) -> Dict[str, float]:
        """Get latest value of each metric."""
        return {key: values[-1] for key, values in self.history.items() if values}

    def get_best(self, metric: str, mode: str = 'max') -> float:
        """
        Get best value of a specific metric.

        Args:
            metric: Name of the metric.
            mode: 'max' or 'min'.

        Returns:
            Best value of the metric.
        """
        if metric not in self.history or not self.history[metric]:
            return float('-inf') if mode == 'max' else float('inf')

        values = self.history[metric]
        return max(values) if mode == 'max' else min(values)


def test_helpers():
    """Test helper functions."""
    print("Testing helper functions...")

    # Test set_seed
    set_seed(42)

    # Test AverageMeter
    meter = AverageMeter()
    meter.update(1.0)
    meter.update(2.0)
    meter.update(3.0)
    assert abs(meter.avg - 2.0) < 1e-6, "AverageMeter test failed"
    print("AverageMeter test passed")

    # Test MetricsTracker
    tracker = MetricsTracker()
    tracker.update({'loss': 0.5, 'dice': 0.8}, epoch=1)
    tracker.update({'loss': 0.4, 'dice': 0.85}, epoch=2)
    history = tracker.get_history()
    assert len(history['loss']) == 2, "MetricsTracker test failed"
    print("MetricsTracker test passed")

    # Test EarlyStopping
    early_stopping = EarlyStopping(patience=3, mode='max', verbose=False)
    assert not early_stopping(0.8), "EarlyStopping test failed"
    assert not early_stopping(0.85), "EarlyStopping test failed"
    assert not early_stopping(0.84), "EarlyStopping test failed"
    assert not early_stopping(0.83), "EarlyStopping test failed"
    print("EarlyStopping test passed")

    print("All helper tests passed!")


if __name__ == "__main__":
    test_helpers()

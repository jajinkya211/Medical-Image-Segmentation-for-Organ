"""
Comprehensive trainer for medical image segmentation.

This module provides a complete training pipeline with:
- Mixed precision training
- Learning rate scheduling
- Model checkpointing
- Metrics tracking and visualization
- Early stopping
"""

from typing import Dict, Optional, Tuple
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from ..metrics import SegmentationMetrics
from ..utils.helpers import save_checkpoint, EarlyStopping, MetricsTracker, AverageMeter
from ..utils.visualization import visualize_prediction, plot_training_history


class SegmentationTrainer:
    """
    Comprehensive trainer for medical image segmentation models.

    Features:
    - Mixed precision training (automatic mixed precision)
    - Learning rate scheduling
    - Model checkpointing (save best and periodic)
    - Comprehensive metrics tracking
    - Visualization of training progress
    - Early stopping
    - Gradient clipping

    Args:
        model: Segmentation model (U-Net, Attention U-Net, etc.).
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to train on ('cuda' or 'cpu').
        scheduler: Optional learning rate scheduler.
        use_amp: Whether to use automatic mixed precision.
        gradient_clip_val: Gradient clipping value (None to disable).
        save_dir: Directory to save checkpoints and logs.

    Example:
        >>> from medical_segmentation.models import UNet
        >>> from medical_segmentation.losses import CombinedLoss
        >>>
        >>> model = UNet(in_channels=1, num_classes=2)
        >>> criterion = CombinedLoss()
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        >>>
        >>> trainer = SegmentationTrainer(
        ...     model=model,
        ...     criterion=criterion,
        ...     optimizer=optimizer,
        ...     device='cuda',
        ... )
        >>>
        >>> trainer.fit(
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     num_epochs=100,
        ... )
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = 'cuda',
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        use_amp: bool = True,
        gradient_clip_val: Optional[float] = None,
        save_dir: str = './checkpoints',
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.use_amp = use_amp and device == 'cuda'
        self.gradient_clip_val = gradient_clip_val
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Metrics
        self.metrics_tracker = MetricsTracker()
        self.best_dice = 0.0
        self.current_epoch = 0

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> float:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader.
            epoch: Current epoch number.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()

        loss_meter = AverageMeter()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)

            # Forward pass with mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    predictions = self.model(images)
                    loss = self.criterion(predictions, masks)

                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.gradient_clip_val is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip_val,
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(images)
                loss = self.criterion(predictions, masks)

                self.optimizer.zero_grad()
                loss.backward()

                if self.gradient_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip_val,
                    )

                self.optimizer.step()

            # Update metrics
            loss_meter.update(loss.item(), images.size(0))

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}',
            })

        return loss_meter.avg

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """
        Validate the model.

        Args:
            val_loader: Validation data loader.
            epoch: Current epoch number.

        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()

        loss_meter = AverageMeter()
        metrics_calc = SegmentationMetrics(threshold=0.5, compute_hausdorff=False)

        all_dice_scores = []
        all_iou_scores = []

        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')

        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            predictions = self.model(images)
            loss = self.criterion(predictions, masks)

            # Compute metrics
            preds_sigmoid = torch.sigmoid(predictions)
            metrics = metrics_calc(preds_sigmoid, masks)

            loss_meter.update(loss.item(), images.size(0))
            all_dice_scores.append(metrics['dice'])
            all_iou_scores.append(metrics['iou'])

            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'dice': f'{np.mean(all_dice_scores):.4f}',
            })

        # Aggregate metrics
        val_metrics = {
            'val_loss': loss_meter.avg,
            'val_dice': np.mean(all_dice_scores),
            'val_iou': np.mean(all_iou_scores),
        }

        return val_metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        early_stopping_patience: Optional[int] = None,
        save_best_only: bool = False,
        save_frequency: int = 5,
        visualize_frequency: int = 10,
    ) -> Dict[str, list]:
        """
        Train the model for multiple epochs.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            num_epochs: Number of epochs to train.
            early_stopping_patience: Patience for early stopping (None to disable).
            save_best_only: If True, only save best model. Otherwise save periodically.
            save_frequency: Save checkpoint every N epochs (if not save_best_only).
            visualize_frequency: Visualize predictions every N epochs.

        Returns:
            Training history dictionary.
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Number of parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Initialize early stopping if requested
        early_stopping = None
        if early_stopping_patience is not None:
            early_stopping = EarlyStopping(
                patience=early_stopping_patience,
                mode='max',
                verbose=True,
            )

        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(train_loader, epoch)

            # Validate
            val_metrics = self.validate(val_loader, epoch)

            # Update metrics tracker
            self.metrics_tracker.update({
                'train_loss': train_loss,
                **val_metrics,
            }, epoch=epoch)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"  Val Dice: {val_metrics['val_dice']:.4f}")
            print(f"  Val IoU: {val_metrics['val_iou']:.4f}")

            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_metrics['val_dice'])
                else:
                    self.scheduler.step()

                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"  Learning Rate: {current_lr:.2e}")

            # Save best model
            if val_metrics['val_dice'] > self.best_dice:
                self.best_dice = val_metrics['val_dice']
                self._save_checkpoint(
                    epoch=epoch,
                    metrics=val_metrics,
                    filename='best_model.pth',
                )
                print(f"  New best model! Dice: {self.best_dice:.4f}")

            # Save periodic checkpoints
            if not save_best_only and epoch % save_frequency == 0:
                self._save_checkpoint(
                    epoch=epoch,
                    metrics=val_metrics,
                    filename=f'checkpoint_epoch_{epoch}.pth',
                )

            # Visualize predictions
            if epoch % visualize_frequency == 0:
                self._visualize_predictions(val_loader, epoch)

            # Early stopping check
            if early_stopping is not None:
                if early_stopping(val_metrics['val_dice']):
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    break

            print("-" * 80)

        # Save final model
        self._save_checkpoint(
            epoch=epoch,
            metrics=val_metrics,
            filename='final_model.pth',
        )

        # Plot training history
        self._plot_history()

        print("\nTraining completed!")
        print(f"Best Dice score: {self.best_dice:.4f}")

        return self.metrics_tracker.get_history()

    def _save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        filename: str,
    ) -> None:
        """Save model checkpoint."""
        save_path = self.save_dir / filename

        save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            metrics=metrics,
            save_path=str(save_path),
            scheduler=self.scheduler,
        )

    @torch.no_grad()
    def _visualize_predictions(
        self,
        val_loader: DataLoader,
        epoch: int,
        num_samples: int = 3,
    ) -> None:
        """Visualize model predictions."""
        self.model.eval()

        # Get a few samples
        images, masks = next(iter(val_loader))
        images = images[:num_samples].to(self.device)
        masks = masks[:num_samples].to(self.device)

        # Get predictions
        predictions = self.model(images)
        predictions = torch.sigmoid(predictions)

        # Convert to numpy
        images_np = images.cpu().numpy()
        masks_np = masks.cpu().numpy()
        predictions_np = predictions.cpu().numpy()

        # Visualize each sample
        vis_dir = self.save_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)

        for i in range(num_samples):
            save_path = vis_dir / f'epoch_{epoch}_sample_{i}.png'

            visualize_prediction(
                image=images_np[i, 0],
                ground_truth=masks_np[i, 0],
                prediction=(predictions_np[i, 0] > 0.5).astype(float),
                save_path=str(save_path),
                title=f'Epoch {epoch} - Sample {i+1}',
                show=False,
            )

        print(f"  Saved visualizations to {vis_dir}")

    def _plot_history(self) -> None:
        """Plot training history."""
        history = self.metrics_tracker.get_history()

        if len(history) == 0:
            return

        save_path = self.save_dir / 'training_history.png'

        plot_training_history(
            history=history,
            save_path=str(save_path),
            show=False,
        )

        print(f"Saved training history plot to {save_path}")


def test_trainer():
    """Test trainer functionality."""
    print("Testing trainer...")

    # This is a placeholder test
    # In practice, you'd test with actual data and model

    print("Trainer test complete (requires actual data and model)")


if __name__ == "__main__":
    test_trainer()

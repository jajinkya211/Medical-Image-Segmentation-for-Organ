"""
Main training script for medical image segmentation.

This script provides a complete training pipeline for U-Net and its variants
on medical image segmentation tasks.

Usage:
    python train.py --data_dir ./data --model unet --epochs 100

For full list of arguments:
    python train.py --help
"""

import argparse
from pathlib import Path
import torch
import torch.nn as nn

from medical_segmentation.config import Config, ModelConfig, DataConfig, TrainingConfig
from medical_segmentation.models import UNet, AttentionUNet, UNetPlusPlus
from medical_segmentation.losses import DiceLoss, FocalLoss, CombinedLoss
from medical_segmentation.data import create_data_loaders
from medical_segmentation.training import SegmentationTrainer
from medical_segmentation.utils import set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train medical image segmentation models'
    )

    # Data arguments
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Path to data directory containing images/ and masks/ subdirectories',
    )
    parser.add_argument(
        '--image_size',
        type=int,
        nargs=2,
        default=[256, 256],
        help='Image size as height width (default: 256 256)',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for training (default: 8)',
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers (default: 4)',
    )

    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        default='unet',
        choices=['unet', 'attention_unet', 'unet_plusplus'],
        help='Model architecture (default: unet)',
    )
    parser.add_argument(
        '--in_channels',
        type=int,
        default=1,
        help='Number of input channels (default: 1 for grayscale)',
    )
    parser.add_argument(
        '--num_classes',
        type=int,
        default=1,
        help='Number of output classes (default: 1 for binary segmentation with binary masks)',
    )

    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs (default: 100)',
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='Learning rate (default: 1e-4)',
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=1e-5,
        help='Weight decay (default: 1e-5)',
    )

    # Loss arguments
    parser.add_argument(
        '--loss',
        type=str,
        default='combined',
        choices=['dice', 'focal', 'combined'],
        help='Loss function (default: combined)',
    )

    # Other arguments
    parser.add_argument(
        '--save_dir',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints (default: ./checkpoints)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)',
    )
    parser.add_argument(
        '--early_stopping_patience',
        type=int,
        default=15,
        help='Early stopping patience (default: 15, set to 0 to disable)',
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from',
    )

    return parser.parse_args()


def create_model(args):
    """Create model based on arguments."""
    model_kwargs = {
        'in_channels': args.in_channels,
        'num_classes': args.num_classes,
        'features': [64, 128, 256, 512],
    }

    if args.model == 'unet':
        model = UNet(**model_kwargs)
    elif args.model == 'attention_unet':
        model = AttentionUNet(**model_kwargs)
    elif args.model == 'unet_plusplus':
        model_kwargs['features'] = [32, 64, 128, 256, 512]
        model = UNetPlusPlus(**model_kwargs)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    print(f"Created {args.model} model")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model


def create_loss(args):
    """Create loss function based on arguments."""
    if args.loss == 'dice':
        criterion = DiceLoss(smooth=1.0)
    elif args.loss == 'focal':
        from medical_segmentation.losses import BinaryFocalLoss
        criterion = BinaryFocalLoss(alpha=0.25, gamma=2.0)
    elif args.loss == 'combined':
        criterion = CombinedLoss(dice_weight=0.5, focal_weight=0.5)
    else:
        raise ValueError(f"Unknown loss: {args.loss}")

    print(f"Using {args.loss} loss")

    return criterion


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Set random seed
    set_seed(args.seed)

    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create data loaders
    print(f"\nLoading data from {args.data_dir}...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=tuple(args.image_size),
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Create model
    print(f"\nCreating model...")
    model = create_model(args)

    # Create loss function
    criterion = create_loss(args)

    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Create learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=1e-7,
    )

    # Create trainer
    trainer = SegmentationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        use_amp=True,
        save_dir=args.save_dir,
    )

    # Resume from checkpoint if specified
    if args.resume is not None:
        print(f"\nResuming from checkpoint: {args.resume}")
        from medical_segmentation.utils import load_checkpoint
        checkpoint = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

    # Train
    print(f"\nStarting training...")
    early_stopping_patience = args.early_stopping_patience if args.early_stopping_patience > 0 else None

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        early_stopping_patience=early_stopping_patience,
        save_best_only=False,
        save_frequency=5,
        visualize_frequency=10,
    )

    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    test_metrics = trainer.validate(test_loader, epoch=args.epochs)
    print(f"Test Metrics:")
    print(f"  Loss: {test_metrics['val_loss']:.4f}")
    print(f"  Dice: {test_metrics['val_dice']:.4f}")
    print(f"  IoU: {test_metrics['val_iou']:.4f}")

    print(f"\nTraining completed successfully!")
    print(f"Checkpoints saved to {args.save_dir}")


if __name__ == '__main__':
    main()

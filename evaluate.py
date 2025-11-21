"""
Evaluation script for medical image segmentation models.

This script evaluates a trained model on a test dataset and computes
comprehensive metrics.

Usage:
    python evaluate.py --checkpoint ./checkpoints/best_model.pth --data_dir ./data
"""

import argparse
from pathlib import Path
import torch
from tqdm import tqdm
import numpy as np
import json

from medical_segmentation.models import UNet, AttentionUNet, UNetPlusPlus
from medical_segmentation.data import MedicalSegmentationDataset
from medical_segmentation.metrics import SegmentationMetrics
from medical_segmentation.utils import load_checkpoint, visualize_prediction, plot_metrics_comparison
from torch.utils.data import DataLoader


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate medical image segmentation models'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint',
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Path to test data directory',
    )
    parser.add_argument(
        '--model',
        type=str,
        default='unet',
        choices=['unet', 'attention_unet', 'unet_plusplus'],
        help='Model architecture (default: unet)',
    )
    parser.add_argument(
        '--image_size',
        type=int,
        nargs=2,
        default=[256, 256],
        help='Image size (default: 256 256)',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size (default: 1)',
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of workers (default: 4)',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./results',
        help='Directory to save results (default: ./results)',
    )
    parser.add_argument(
        '--num_visualizations',
        type=int,
        default=10,
        help='Number of predictions to visualize (default: 10)',
    )
    parser.add_argument(
        '--compute_hausdorff',
        action='store_true',
        help='Compute Hausdorff distance (slower)',
    )

    return parser.parse_args()


def create_model(args):
    """
    Create model based on arguments.

    IMPORTANT: For binary segmentation (e.g., brain tumor detection):
    - Use num_classes=1
    - Masks should be binary [0, 1]
    - Apply sigmoid activation during inference
    """
    model_kwargs = {
        'in_channels': 1,
        'num_classes': 1,  # Binary segmentation (tumor vs background)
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

    return model


@torch.no_grad()
def evaluate_model(
    model,
    data_loader,
    device,
    compute_hausdorff=False,
):
    """
    Evaluate model on dataset.

    Args:
        model: Model to evaluate.
        data_loader: Data loader.
        device: Device to use.
        compute_hausdorff: Whether to compute Hausdorff distance.

    Returns:
        Dictionary of aggregated metrics.
    """
    model.eval()

    metrics_calc = SegmentationMetrics(
        threshold=0.5,
        compute_hausdorff=compute_hausdorff,
    )

    all_metrics = {
        'dice': [],
        'iou': [],
        'sensitivity': [],
        'specificity': [],
        'precision': [],
        'accuracy': [],
    }

    if compute_hausdorff:
        all_metrics['hausdorff_distance'] = []
        all_metrics['average_surface_distance'] = []

    pbar = tqdm(data_loader, desc='Evaluating')

    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        # Forward pass
        predictions = model(images)
        predictions = torch.sigmoid(predictions)

        # Compute metrics
        metrics = metrics_calc(predictions, masks)

        # Accumulate
        for key, value in metrics.items():
            if key in all_metrics:
                all_metrics[key].append(value)

        # Update progress bar
        pbar.set_postfix({'dice': f'{np.mean(all_metrics["dice"]):.4f}'})

    # Aggregate metrics (mean and std)
    aggregated_metrics = {}
    for key, values in all_metrics.items():
        # Filter out inf values for HD and ASD
        if key in ['hausdorff_distance', 'average_surface_distance']:
            values = [v for v in values if not np.isinf(v)]

        if values:
            aggregated_metrics[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
            }
        else:
            aggregated_metrics[key] = {
                'mean': float('inf'),
                'std': 0,
                'min': float('inf'),
                'max': float('inf'),
            }

    return aggregated_metrics


def visualize_predictions(
    model,
    dataset,
    device,
    output_dir,
    num_samples=10,
):
    """Visualize predictions on random samples."""
    model.eval()

    vis_dir = Path(output_dir) / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Get random indices
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    for idx in tqdm(indices, desc='Visualizing'):
        image, mask = dataset[idx]

        # Add batch dimension
        image_tensor = image.unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            prediction = model(image_tensor)
            prediction = torch.sigmoid(prediction)

        # Convert to numpy
        image_np = image.squeeze().cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy()
        prediction_np = prediction.squeeze().cpu().numpy()

        # Visualize
        save_path = vis_dir / f'prediction_{idx}.png'

        visualize_prediction(
            image=image_np,
            ground_truth=mask_np,
            prediction=(prediction_np > 0.5).astype(float),
            save_path=str(save_path),
            title=f'Test Sample {idx}',
            show=False,
        )

    print(f"Saved {len(indices)} visualizations to {vis_dir}")


def main():
    """Main evaluation function."""
    args = parse_args()

    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create model
    print(f"\nCreating model...")
    model = create_model(args)

    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}...")
    load_checkpoint(
        checkpoint_path=args.checkpoint,
        model=model,
        device=device,
    )

    # Create dataset
    print(f"\nLoading test data from {args.data_dir}...")
    test_dataset = MedicalSegmentationDataset(
        data_dir=args.data_dir,
        image_size=tuple(args.image_size),
        mode='test',
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"Test set size: {len(test_dataset)}")

    # Evaluate
    print(f"\nEvaluating model...")
    metrics = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        compute_hausdorff=args.compute_hausdorff,
    )

    # Print results
    print(f"\n{'='*50}")
    print(f"Evaluation Results")
    print(f"{'='*50}")

    for metric_name, values in metrics.items():
        print(f"\n{metric_name.upper().replace('_', ' ')}:")
        print(f"  Mean: {values['mean']:.4f}")
        print(f"  Std:  {values['std']:.4f}")
        print(f"  Min:  {values['min']:.4f}")
        print(f"  Max:  {values['max']:.4f}")

    # Save results to JSON
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"\nSaved results to {results_path}")

    # Visualize predictions
    if args.num_visualizations > 0:
        print(f"\nVisualizing {args.num_visualizations} predictions...")
        visualize_predictions(
            model=model,
            dataset=test_dataset,
            device=device,
            output_dir=output_dir,
            num_samples=args.num_visualizations,
        )

    print(f"\nEvaluation completed successfully!")
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()

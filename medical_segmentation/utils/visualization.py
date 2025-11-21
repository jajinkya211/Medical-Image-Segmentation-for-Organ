"""
Visualization utilities for medical image segmentation.

This module provides functions for visualizing:
- Predictions vs ground truth
- Training history and metrics
- Segmentation overlays
- Error maps and analysis
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import torch


def visualize_prediction(
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Visualize segmentation results.

    Creates a 2x3 grid showing:
    - Original image
    - Ground truth mask
    - Predicted mask
    - Overlay (image + prediction)
    - Comparison (GT in green, Pred in red)
    - Error map

    Args:
        image: Input image (H, W) or (H, W, 1).
        ground_truth: Ground truth mask (H, W).
        prediction: Predicted mask (H, W).
        save_path: Optional path to save the figure.
        title: Optional title for the figure.
        show: Whether to display the figure.

    Returns:
        Matplotlib figure object.
    """
    # Ensure 2D arrays
    if image.ndim == 3:
        image = image.squeeze()
    if ground_truth.ndim == 3:
        ground_truth = ground_truth.squeeze()
    if prediction.ndim == 3:
        prediction = prediction.squeeze()

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    if title is not None:
        fig.suptitle(title, fontsize=16, fontweight='bold')

    # Original image
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=12)
    axes[0, 0].axis('off')

    # Ground truth
    axes[0, 1].imshow(ground_truth, cmap='jet', vmin=0, vmax=1)
    axes[0, 1].set_title('Ground Truth', fontsize=12)
    axes[0, 1].axis('off')

    # Prediction
    axes[0, 2].imshow(prediction, cmap='jet', vmin=0, vmax=1)
    axes[0, 2].set_title('Prediction', fontsize=12)
    axes[0, 2].axis('off')

    # Overlay
    axes[1, 0].imshow(image, cmap='gray')
    axes[1, 0].imshow(prediction, cmap='jet', alpha=0.4, vmin=0, vmax=1)
    axes[1, 0].set_title('Overlay (Image + Prediction)', fontsize=12)
    axes[1, 0].axis('off')

    # Comparison (GT vs Pred)
    axes[1, 1].imshow(image, cmap='gray')
    axes[1, 1].imshow(ground_truth, cmap='Greens', alpha=0.5, vmin=0, vmax=1)
    axes[1, 1].imshow(prediction, cmap='Reds', alpha=0.5, vmin=0, vmax=1)
    axes[1, 1].set_title('Comparison (GT: Green, Pred: Red)', fontsize=12)
    axes[1, 1].axis('off')

    # Error map
    error = np.abs(ground_truth - prediction)
    im = axes[1, 2].imshow(error, cmap='hot', vmin=0, vmax=1)
    axes[1, 2].set_title('Error Map', fontsize=12)
    axes[1, 2].axis('off')
    plt.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    # Save if path provided
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    # Show if requested
    if show:
        plt.show()
    else:
        plt.close()

    return fig


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot training history (loss and metrics over epochs).

    Args:
        history: Dictionary containing training metrics:
                 - 'train_loss': Training loss per epoch
                 - 'val_loss': Validation loss per epoch
                 - 'val_dice': Validation Dice score per epoch
                 - 'val_iou': Validation IoU per epoch (optional)
        save_path: Optional path to save the figure.
        show: Whether to display the figure.

    Returns:
        Matplotlib figure object.
    """
    # Determine number of subplots needed
    num_plots = 2  # Loss and Dice are always present
    if 'val_iou' in history:
        num_plots = 3

    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 5))

    if num_plots == 2:
        axes = [axes[0], axes[1]]
    else:
        axes = [axes[0], axes[1], axes[2]]

    epochs = range(1, len(history['train_loss']) + 1)

    # Plot loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Plot Dice score
    axes[1].plot(epochs, history['val_dice'], 'g-', label='Val Dice', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Dice Score', fontsize=12)
    axes[1].set_title('Validation Dice Score', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    # Plot IoU if available
    if num_plots == 3 and 'val_iou' in history:
        axes[2].plot(epochs, history['val_iou'], 'm-', label='Val IoU', linewidth=2)
        axes[2].set_xlabel('Epoch', fontsize=12)
        axes[2].set_ylabel('IoU Score', fontsize=12)
        axes[2].set_title('Validation IoU Score', fontsize=14, fontweight='bold')
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim([0, 1])

    plt.tight_layout()

    # Save if path provided
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")

    # Show if requested
    if show:
        plt.show()
    else:
        plt.close()

    return fig


def create_comparison_plot(
    images: List[np.ndarray],
    titles: List[str],
    num_cols: int = 4,
    figsize: Tuple[int, int] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Create a comparison plot of multiple images.

    Args:
        images: List of images to display.
        titles: List of titles for each image.
        num_cols: Number of columns in the grid.
        figsize: Figure size (width, height). If None, auto-computed.
        save_path: Optional path to save the figure.
        show: Whether to display the figure.

    Returns:
        Matplotlib figure object.
    """
    num_images = len(images)
    num_rows = (num_images + num_cols - 1) // num_cols

    if figsize is None:
        figsize = (4 * num_cols, 4 * num_rows)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)

    # Flatten axes for easier indexing
    if num_rows == 1 and num_cols == 1:
        axes = [axes]
    elif num_rows == 1 or num_cols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()

    for idx in range(num_images):
        img = images[idx]

        # Ensure 2D
        if img.ndim == 3:
            img = img.squeeze()

        axes[idx].imshow(img, cmap='gray')
        axes[idx].set_title(titles[idx], fontsize=10)
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def save_prediction_overlay(
    image: np.ndarray,
    prediction: np.ndarray,
    save_path: str,
    alpha: float = 0.5,
) -> None:
    """
    Save an overlay of image and prediction.

    Args:
        image: Input image (H, W).
        prediction: Predicted mask (H, W).
        save_path: Path to save the overlay image.
        alpha: Transparency of the overlay.
    """
    # Ensure 2D
    if image.ndim == 3:
        image = image.squeeze()
    if prediction.ndim == 3:
        prediction = prediction.squeeze()

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(image, cmap='gray')
    ax.imshow(prediction, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close()

    print(f"Saved overlay to {save_path}")


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot comparison of metrics across different models.

    Args:
        metrics_dict: Dictionary mapping model names to their metrics.
                     Example: {'UNet': {'dice': 0.85, 'iou': 0.75}, ...}
        save_path: Optional path to save the figure.
        show: Whether to display the figure.

    Returns:
        Matplotlib figure object.
    """
    # Extract model names and metrics
    models = list(metrics_dict.keys())
    metric_names = list(next(iter(metrics_dict.values())).keys())

    # Create bar plot
    num_metrics = len(metric_names)
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 5))

    if num_metrics == 1:
        axes = [axes]

    x = np.arange(len(models))
    width = 0.6

    for idx, metric_name in enumerate(metric_names):
        values = [metrics_dict[model][metric_name] for model in models]

        axes[idx].bar(x, values, width, label=metric_name)
        axes[idx].set_xlabel('Model', fontsize=12)
        axes[idx].set_ylabel(metric_name.capitalize(), fontsize=12)
        axes[idx].set_title(f'{metric_name.capitalize()} Comparison', fontsize=14, fontweight='bold')
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels(models, rotation=45, ha='right')
        axes[idx].set_ylim([0, 1])
        axes[idx].grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved metrics comparison to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig


def test_visualization():
    """Test visualization functions."""
    print("Testing visualization functions...")

    # Create sample data
    image = np.random.rand(256, 256)
    ground_truth = (np.random.rand(256, 256) > 0.5).astype(float)
    prediction = (np.random.rand(256, 256) > 0.5).astype(float)

    # Test visualize_prediction
    fig = visualize_prediction(
        image, ground_truth, prediction,
        title="Test Segmentation",
        show=False,
    )
    plt.close(fig)

    # Test plot_training_history
    history = {
        'train_loss': [0.5, 0.4, 0.3, 0.2],
        'val_loss': [0.6, 0.5, 0.4, 0.3],
        'val_dice': [0.7, 0.75, 0.8, 0.85],
        'val_iou': [0.6, 0.65, 0.7, 0.75],
    }
    fig = plot_training_history(history, show=False)
    plt.close(fig)

    # Test create_comparison_plot
    images = [np.random.rand(128, 128) for _ in range(6)]
    titles = [f"Image {i+1}" for i in range(6)]
    fig = create_comparison_plot(images, titles, show=False)
    plt.close(fig)

    print("All visualization tests passed!")


if __name__ == "__main__":
    test_visualization()

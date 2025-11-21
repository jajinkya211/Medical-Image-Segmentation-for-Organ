"""
Configuration file for medical image segmentation.

This module contains all configuration parameters for training, validation,
and inference of medical image segmentation models.
"""

from dataclasses import dataclass
from typing import Tuple, List
import torch


@dataclass
class ModelConfig:
    """Configuration for model architecture."""

    model_type: str = "unet"  # Options: "unet", "attention_unet", "unet_plusplus"
    in_channels: int = 1  # Grayscale medical images
    num_classes: int = 2  # Binary segmentation (background + foreground)
    features: List[int] = None  # Feature channels for encoder/decoder
    pretrained_backbone: bool = False

    def __post_init__(self):
        if self.features is None:
            self.features = [64, 128, 256, 512]


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""

    data_dir: str = "./data"
    image_size: Tuple[int, int] = (256, 256)
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True

    # Augmentation parameters
    use_augmentation: bool = True
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.0  # Usually avoid for medical images
    rotation_range: Tuple[float, float] = (-15.0, 15.0)
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    elastic_deform_prob: float = 0.3
    gaussian_noise_prob: float = 0.2

    # Normalization
    normalize_method: str = "percentile"  # Options: "percentile", "minmax", "zscore"
    percentile_range: Tuple[float, float] = (2.0, 98.0)


@dataclass
class TrainingConfig:
    """Configuration for training procedure."""

    # Training parameters
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5

    # Loss function
    loss_type: str = "combined"  # Options: "dice", "focal", "bce", "combined"
    dice_weight: float = 0.5
    focal_weight: float = 0.5
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # Optimization
    optimizer: str = "adam"  # Options: "adam", "adamw", "sgd"
    momentum: float = 0.9  # For SGD

    # Learning rate scheduling
    use_scheduler: bool = True
    scheduler_type: str = "plateau"  # Options: "plateau", "cosine", "step"
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    scheduler_min_lr: float = 1e-7

    # Mixed precision training
    use_amp: bool = True

    # Early stopping
    use_early_stopping: bool = True
    early_stopping_patience: int = 15

    # Checkpointing
    save_dir: str = "./checkpoints"
    save_best_only: bool = False
    save_frequency: int = 5  # Save every N epochs

    # Logging
    log_interval: int = 10  # Log every N batches
    visualize_interval: int = 5  # Visualize predictions every N epochs

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Reproducibility
    seed: int = 42
    deterministic: bool = True


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""

    checkpoint_path: str = "./checkpoints/best_model.pth"
    output_dir: str = "./results"

    # Inference
    batch_size: int = 1
    tta: bool = False  # Test-time augmentation
    tta_transforms: List[str] = None  # ["hflip", "vflip", "rotate"]

    # Metrics
    threshold: float = 0.5
    compute_per_class_metrics: bool = True

    # Visualization
    save_predictions: bool = True
    save_overlays: bool = True
    num_visualizations: int = 10

    def __post_init__(self):
        if self.tta_transforms is None:
            self.tta_transforms = ["hflip"]


@dataclass
class Config:
    """Main configuration object combining all sub-configurations."""

    model: ModelConfig = None
    data: DataConfig = None
    training: TrainingConfig = None
    evaluation: EvaluationConfig = None

    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()


def get_default_config() -> Config:
    """
    Get default configuration for medical image segmentation.

    Returns:
        Config: Default configuration object with all parameters set.
    """
    return Config()


def get_config_for_dataset(dataset_name: str) -> Config:
    """
    Get optimized configuration for specific datasets.

    Args:
        dataset_name: Name of the dataset ("brain_mri", "liver_ct", "lung_ct").

    Returns:
        Config: Configuration object optimized for the specified dataset.

    Raises:
        ValueError: If dataset_name is not recognized.
    """
    config = Config()

    if dataset_name == "brain_mri":
        # Brain MRI specific settings
        config.model.in_channels = 1
        config.model.num_classes = 2  # Binary: tumor vs background
        config.data.image_size = (256, 256)
        config.data.vertical_flip_prob = 0.0  # Don't flip brains vertically
        config.training.num_epochs = 150
        config.training.learning_rate = 1e-4

    elif dataset_name == "liver_ct":
        # Liver CT specific settings
        config.model.num_classes = 3  # Background, liver, tumor
        config.data.image_size = (512, 512)
        config.data.normalize_method = "percentile"
        config.training.num_epochs = 200
        config.training.learning_rate = 5e-5

    elif dataset_name == "lung_ct":
        # Lung CT specific settings
        config.model.num_classes = 2
        config.data.image_size = (512, 512)
        config.training.num_epochs = 100
        config.training.learning_rate = 1e-4

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Supported datasets: brain_mri, liver_ct, lung_ct"
        )

    return config

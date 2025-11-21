"""
PyTorch Dataset classes for medical image segmentation.

This module provides Dataset classes for loading medical images in various
formats (PNG, JPEG, NIfTI, DICOM) and preparing them for training.
"""

from typing import Tuple, Optional, List, Callable
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import cv2
from glob import glob

from .preprocessing import MedicalImagePreprocessor
from .augmentation import MedicalImageAugmentation


class MedicalSegmentationDataset(Dataset):
    """
    PyTorch Dataset for medical image segmentation.

    Loads image-mask pairs from directory structure:
        data_dir/
            images/
                image1.png
                image2.png
                ...
            masks/
                image1.png
                image2.png
                ...

    Args:
        data_dir: Root directory containing 'images' and 'masks' subdirectories.
        image_size: Target image size as (height, width).
        transform: Optional augmentation transform.
        preprocessing: Optional preprocessing function.
        mode: Dataset mode - 'train', 'val', or 'test'.
        file_extension: Image file extension. Default: 'png'.

    Example:
        >>> dataset = MedicalSegmentationDataset(
        ...     data_dir='./data',
        ...     image_size=(256, 256),
        ...     mode='train',
        ... )
        >>> image, mask = dataset[0]
        >>> print(f"Image shape: {image.shape}, Mask shape: {mask.shape}")
    """

    def __init__(
        self,
        data_dir: str,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        preprocessing: Optional[MedicalImagePreprocessor] = None,
        mode: str = 'train',
        file_extension: str = 'png',
    ) -> None:
        super().__init__()

        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.transform = transform
        self.mode = mode

        # Initialize preprocessor if not provided
        if preprocessing is None:
            self.preprocessing = MedicalImagePreprocessor(
                target_size=image_size,
                normalization_method='percentile',
            )
        else:
            self.preprocessing = preprocessing

        # Get image and mask paths
        self.images_dir = self.data_dir / 'images'
        self.masks_dir = self.data_dir / 'masks'

        # Find all images
        self.image_paths = sorted(
            glob(str(self.images_dir / f'*.{file_extension}'))
        )

        if len(self.image_paths) == 0:
            raise ValueError(
                f"No images found in {self.images_dir} with extension {file_extension}"
            )

        # Get corresponding mask paths
        self.mask_paths = []
        for img_path in self.image_paths:
            img_name = Path(img_path).name
            mask_path = self.masks_dir / img_name
            if mask_path.exists():
                self.mask_paths.append(str(mask_path))
            else:
                raise ValueError(f"Mask not found for image: {img_path}")

        print(f"Loaded {len(self.image_paths)} images from {data_dir}")

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset.

        Args:
            idx: Index of the sample.

        Returns:
            Tuple of (image, mask) as torch tensors.
            - image: (1, H, W) float tensor in [0, 1]
            - mask: (1, H, W) float tensor in {0, 1}
        """
        # Load image and mask
        image = self._load_image(self.image_paths[idx])
        mask = self._load_mask(self.mask_paths[idx])

        # Preprocess
        image, mask = self.preprocessing.preprocess_pair(image, mask)

        # Apply augmentation (only in train mode)
        if self.mode == 'train' and self.transform is not None:
            image, mask = self.transform(image, mask)

        # Convert to torch tensors
        # Add channel dimension if needed
        if image.ndim == 2:
            image = image[np.newaxis, :]  # (1, H, W)
        else:
            image = image.transpose(2, 0, 1)  # (C, H, W)

        if mask.ndim == 2:
            mask = mask[np.newaxis, :]  # (1, H, W)

        image = torch.from_numpy(image.copy()).float()
        mask = torch.from_numpy(mask.copy()).float()

        return image, mask

    def _load_image(self, path: str) -> np.ndarray:
        """
        Load image from path.

        Args:
            path: Path to image file.

        Returns:
            Image as numpy array.
        """
        # Load as grayscale
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"Failed to load image: {path}")

        image = image.astype(np.float32)

        return image

    def _load_mask(self, path: str) -> np.ndarray:
        """
        Load mask from path.

        Handles both .png and .tif files. Automatically converts mask values
        to binary [0, 1] format:
        - Original values 0-127 → 0 (background)
        - Original values 128-255 → 1 (foreground/tumor)

        This works for:
        - .tif masks with values {0, 255}
        - .png masks with values {0, 255}
        - Any grayscale mask format

        Args:
            path: Path to mask file (.png, .tif, etc.).

        Returns:
            Mask as numpy array with binary values in [0, 1].
        """
        # Load as grayscale
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Failed to load mask: {path}")

        # Binarize mask (threshold at 127)
        # This converts {0, 255} masks to {0, 1}
        mask = (mask > 127).astype(np.float32)

        return mask

    def get_image_path(self, idx: int) -> str:
        """Get the path of image at index."""
        return self.image_paths[idx]

    def get_mask_path(self, idx: int) -> str:
        """Get the path of mask at index."""
        return self.mask_paths[idx]


class MultiClassSegmentationDataset(MedicalSegmentationDataset):
    """
    Dataset for multi-class segmentation.

    Extends MedicalSegmentationDataset to handle multi-class masks.

    Args:
        num_classes: Number of classes (including background).
        All other args same as MedicalSegmentationDataset.
    """

    def __init__(
        self,
        data_dir: str,
        num_classes: int,
        image_size: Tuple[int, int] = (256, 256),
        transform: Optional[Callable] = None,
        preprocessing: Optional[MedicalImagePreprocessor] = None,
        mode: str = 'train',
        file_extension: str = 'png',
    ) -> None:
        super().__init__(
            data_dir=data_dir,
            image_size=image_size,
            transform=transform,
            preprocessing=preprocessing,
            mode=mode,
            file_extension=file_extension,
        )
        self.num_classes = num_classes

    def _load_mask(self, path: str) -> np.ndarray:
        """
        Load multi-class mask from path.

        Args:
            path: Path to mask file.

        Returns:
            Mask as numpy array with class indices.
        """
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Failed to load mask: {path}")

        # Ensure values are in valid range [0, num_classes-1]
        mask = np.clip(mask, 0, self.num_classes - 1).astype(np.int64)

        return mask


def create_data_loaders(
    data_dir: str,
    batch_size: int = 8,
    image_size: Tuple[int, int] = (256, 256),
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 4,
    pin_memory: bool = True,
    use_augmentation: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.

    Args:
        data_dir: Root directory containing data.
        batch_size: Batch size for training.
        image_size: Target image size.
        train_split: Fraction of data for training.
        val_split: Fraction of data for validation.
        test_split: Fraction of data for testing.
        num_workers: Number of workers for data loading.
        pin_memory: Whether to pin memory for faster GPU transfer.
        use_augmentation: Whether to use augmentation for training.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).

    Example:
        >>> train_loader, val_loader, test_loader = create_data_loaders(
        ...     data_dir='./data',
        ...     batch_size=8,
        ...     image_size=(256, 256),
        ... )
    """
    # Create full dataset
    full_dataset = MedicalSegmentationDataset(
        data_dir=data_dir,
        image_size=image_size,
        mode='train',
    )

    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size

    # Split dataset
    torch.manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
    )

    # Add augmentation to training dataset
    if use_augmentation:
        from .augmentation import get_training_augmentation

        train_transform = get_training_augmentation(image_size=image_size)

        # Create new dataset with augmentation
        train_dataset_aug = MedicalSegmentationDataset(
            data_dir=data_dir,
            image_size=image_size,
            transform=train_transform,
            mode='train',
        )

        # Use same indices as train_dataset
        train_dataset_aug.image_paths = [
            full_dataset.image_paths[i] for i in train_dataset.indices
        ]
        train_dataset_aug.mask_paths = [
            full_dataset.mask_paths[i] for i in train_dataset.indices
        ]

        train_dataset = train_dataset_aug

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"Created data loaders:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val: {len(val_dataset)} samples")
    print(f"  Test: {len(test_dataset)} samples")

    return train_loader, val_loader, test_loader


def test_dataset():
    """Test dataset functionality."""
    print("Testing dataset...")

    # This is a placeholder test
    # In practice, you'd have actual data to test with

    print("Dataset test complete (requires actual data)")


if __name__ == "__main__":
    test_dataset()

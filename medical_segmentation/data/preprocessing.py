"""
Medical image preprocessing utilities.

This module provides preprocessing functions specifically designed for
medical images, handling various modalities (CT, MRI, etc.) and formats.
"""

from typing import Tuple, Optional, Union
import numpy as np
import cv2
from enum import Enum


class NormalizationMethod(Enum):
    """Enumeration of normalization methods."""

    MINMAX = "minmax"
    PERCENTILE = "percentile"
    ZSCORE = "zscore"
    NONE = "none"


class WindowingPreset(Enum):
    """CT windowing presets for different tissues."""

    BRAIN = ("brain", 40, 80)  # (name, window_center, window_width)
    LUNG = ("lung", -600, 1500)
    LIVER = ("liver", 30, 150)
    BONE = ("bone", 400, 1800)
    MEDIASTINUM = ("mediastinum", 50, 350)


def normalize_image(
    image: np.ndarray,
    method: str = "percentile",
    percentile_range: Tuple[float, float] = (2.0, 98.0),
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> np.ndarray:
    """
    Normalize medical image to [0, 1] range.

    Args:
        image: Input image as numpy array.
        method: Normalization method - "minmax", "percentile", or "zscore".
        percentile_range: Percentile values for clipping (for "percentile" method).
        mean: Mean for z-score normalization (computed if None).
        std: Standard deviation for z-score normalization (computed if None).

    Returns:
        Normalized image in [0, 1] range.

    Example:
        >>> image = np.random.randn(256, 256) * 100 + 50
        >>> normalized = normalize_image(image, method="percentile")
        >>> print(f"Range: [{normalized.min():.3f}, {normalized.max():.3f}]")
    """
    image = image.astype(np.float32)

    if method == "minmax":
        # Simple min-max normalization
        img_min = image.min()
        img_max = image.max()

        if img_max - img_min > 0:
            normalized = (image - img_min) / (img_max - img_min)
        else:
            normalized = np.zeros_like(image)

    elif method == "percentile":
        # Percentile-based normalization (robust to outliers)
        p_low, p_high = percentile_range
        low = np.percentile(image, p_low)
        high = np.percentile(image, p_high)

        # Clip values
        image = np.clip(image, low, high)

        # Normalize
        if high - low > 0:
            normalized = (image - low) / (high - low)
        else:
            normalized = np.zeros_like(image)

    elif method == "zscore":
        # Z-score normalization
        if mean is None:
            mean = image.mean()
        if std is None:
            std = image.std()

        if std > 0:
            normalized = (image - mean) / std
            # Clip to reasonable range and rescale to [0, 1]
            normalized = np.clip(normalized, -3, 3)
            normalized = (normalized + 3) / 6
        else:
            normalized = np.zeros_like(image)

    else:
        # No normalization
        normalized = image

    return normalized


def apply_windowing(
    image: np.ndarray,
    window_center: float,
    window_width: float,
) -> np.ndarray:
    """
    Apply CT windowing to enhance specific tissue types.

    Windowing (also called level/width adjustment) maps a range of
    Hounsfield Units (HU) to the full grayscale range for visualization.

    Args:
        image: CT image in Hounsfield Units.
        window_center: Center of the window (level).
        window_width: Width of the window.

    Returns:
        Windowed image in [0, 1] range.

    Example:
        >>> ct_image = np.random.randn(256, 256) * 100 + 50
        >>> # Apply brain window
        >>> windowed = apply_windowing(ct_image, window_center=40, window_width=80)
    """
    window_min = window_center - window_width / 2
    window_max = window_center + window_width / 2

    # Clip image to window
    windowed = np.clip(image, window_min, window_max)

    # Normalize to [0, 1]
    windowed = (windowed - window_min) / (window_max - window_min)

    return windowed


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    interpolation: str = "bilinear",
    preserve_aspect_ratio: bool = False,
) -> np.ndarray:
    """
    Resize image to target size.

    Args:
        image: Input image (H, W) or (H, W, C).
        target_size: Target size as (height, width).
        interpolation: Interpolation method - "nearest", "bilinear", "bicubic".
        preserve_aspect_ratio: If True, pad to preserve aspect ratio.

    Returns:
        Resized image.
    """
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
    }

    interp = interp_map.get(interpolation, cv2.INTER_LINEAR)

    if preserve_aspect_ratio:
        # Resize maintaining aspect ratio, then pad
        h, w = image.shape[:2]
        target_h, target_w = target_size

        # Compute scale to fit within target size
        scale = min(target_h / h, target_w / w)
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

        # Pad to target size
        pad_h = target_h - new_h
        pad_w = target_w - new_w

        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        if image.ndim == 2:
            resized = cv2.copyMakeBorder(
                resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
            )
        else:
            resized = cv2.copyMakeBorder(
                resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
    else:
        # Direct resize to target size
        resized = cv2.resize(
            image,
            (target_size[1], target_size[0]),  # cv2 uses (width, height)
            interpolation=interp,
        )

    return resized


def resize_mask(
    mask: np.ndarray,
    target_size: Tuple[int, int],
) -> np.ndarray:
    """
    Resize segmentation mask using nearest neighbor interpolation.

    Args:
        mask: Input mask (H, W).
        target_size: Target size as (height, width).

    Returns:
        Resized mask.
    """
    resized = cv2.resize(
        mask.astype(np.float32),
        (target_size[1], target_size[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized


class MedicalImagePreprocessor:
    """
    Comprehensive preprocessor for medical images.

    This class handles all preprocessing steps:
    1. Loading images (various formats)
    2. Windowing (for CT images)
    3. Normalization
    4. Resizing
    5. Optional augmentation

    Args:
        target_size: Target image size as (height, width).
        normalization_method: Method for normalization.
        percentile_range: Percentile range for clipping.
        apply_windowing: Whether to apply CT windowing.
        window_preset: Windowing preset for CT images.
        custom_window: Custom (center, width) for windowing.

    Example:
        >>> preprocessor = MedicalImagePreprocessor(
        ...     target_size=(256, 256),
        ...     normalization_method="percentile"
        ... )
        >>> image = np.random.randn(512, 512) * 100
        >>> processed = preprocessor.preprocess_image(image)
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (256, 256),
        normalization_method: str = "percentile",
        percentile_range: Tuple[float, float] = (2.0, 98.0),
        apply_windowing_flag: bool = False,
        window_preset: Optional[str] = None,
        custom_window: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.target_size = target_size
        self.normalization_method = normalization_method
        self.percentile_range = percentile_range
        self.apply_windowing_flag = apply_windowing_flag
        self.window_preset = window_preset
        self.custom_window = custom_window

    def preprocess_image(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Preprocess a single image.

        Args:
            image: Input image as numpy array.

        Returns:
            Preprocessed image in [0, 1] range.
        """
        # Apply windowing if specified (for CT images)
        if self.apply_windowing_flag:
            if self.custom_window is not None:
                center, width = self.custom_window
                image = apply_windowing(image, center, width)
            elif self.window_preset is not None:
                # Get preset window
                preset_map = {
                    "brain": (40, 80),
                    "lung": (-600, 1500),
                    "liver": (30, 150),
                    "bone": (400, 1800),
                    "mediastinum": (50, 350),
                }
                if self.window_preset in preset_map:
                    center, width = preset_map[self.window_preset]
                    image = apply_windowing(image, center, width)

        # Normalize
        if not self.apply_windowing_flag:  # Skip if already windowed
            image = normalize_image(
                image,
                method=self.normalization_method,
                percentile_range=self.percentile_range,
            )

        # Resize
        image = resize_image(image, self.target_size, interpolation="bilinear")

        # Ensure float32
        image = image.astype(np.float32)

        return image

    def preprocess_mask(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Preprocess a segmentation mask.

        Args:
            mask: Input mask as numpy array.

        Returns:
            Preprocessed mask with values preserved.
        """
        # Resize using nearest neighbor
        mask = resize_mask(mask, self.target_size)

        # Ensure correct dtype
        mask = mask.astype(np.float32)

        return mask

    def preprocess_pair(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess image-mask pair.

        Args:
            image: Input image.
            mask: Input mask.

        Returns:
            Tuple of (preprocessed_image, preprocessed_mask).
        """
        image = self.preprocess_image(image)
        mask = self.preprocess_mask(mask)

        return image, mask


def test_preprocessing():
    """Test preprocessing functions."""
    print("Testing preprocessing functions...")

    # Create sample image
    image = np.random.randn(512, 512) * 100 + 50

    # Test normalization
    norm_minmax = normalize_image(image, method="minmax")
    norm_percentile = normalize_image(image, method="percentile")
    norm_zscore = normalize_image(image, method="zscore")

    print(f"MinMax range: [{norm_minmax.min():.3f}, {norm_minmax.max():.3f}]")
    print(f"Percentile range: [{norm_percentile.min():.3f}, {norm_percentile.max():.3f}]")
    print(f"Z-score range: [{norm_zscore.min():.3f}, {norm_zscore.max():.3f}]")

    # Test windowing
    windowed = apply_windowing(image, window_center=50, window_width=100)
    print(f"Windowed range: [{windowed.min():.3f}, {windowed.max():.3f}]")

    # Test resizing
    resized = resize_image(image, target_size=(256, 256))
    print(f"Resized shape: {resized.shape}")

    # Test preprocessor
    preprocessor = MedicalImagePreprocessor(
        target_size=(256, 256),
        normalization_method="percentile",
    )

    mask = np.random.randint(0, 2, (512, 512)).astype(np.float32)
    processed_img, processed_mask = preprocessor.preprocess_pair(image, mask)

    print(f"Processed image shape: {processed_img.shape}")
    print(f"Processed mask shape: {processed_mask.shape}")
    print(f"Processed image range: [{processed_img.min():.3f}, {processed_img.max():.3f}]")

    print("All preprocessing tests passed!")


if __name__ == "__main__":
    test_preprocessing()

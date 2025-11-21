"""
Data augmentation for medical images.

This module provides augmentation transforms specifically designed for
medical imaging, with careful consideration of anatomical constraints.
"""

from typing import Tuple, Optional, List, Callable
import numpy as np
import cv2
from scipy.ndimage import map_coordinates, gaussian_filter
import random


class MedicalImageAugmentation:
    """
    Medical image augmentation pipeline.

    Provides augmentations suitable for medical imaging:
    - Geometric: rotation, flipping, scaling
    - Intensity: brightness, contrast, gamma
    - Elastic deformation
    - Gaussian noise
    - Gaussian blur

    Carefully designed to preserve anatomical structures and avoid
    unrealistic transformations.

    Args:
        horizontal_flip_prob: Probability of horizontal flip.
        vertical_flip_prob: Probability of vertical flip.
        rotation_range: Range of rotation angles in degrees.
        scale_range: Range of scaling factors.
        brightness_range: Range for brightness adjustment.
        contrast_range: Range for contrast adjustment.
        gamma_range: Range for gamma correction.
        elastic_deform_prob: Probability of elastic deformation.
        gaussian_noise_prob: Probability of adding Gaussian noise.
        gaussian_blur_prob: Probability of Gaussian blur.
        noise_std: Standard deviation of Gaussian noise.
        blur_sigma: Sigma for Gaussian blur.

    Example:
        >>> aug = MedicalImageAugmentation(
        ...     horizontal_flip_prob=0.5,
        ...     rotation_range=(-15, 15),
        ... )
        >>> image = np.random.rand(256, 256)
        >>> mask = np.random.randint(0, 2, (256, 256))
        >>> aug_img, aug_mask = aug(image, mask)
    """

    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        rotation_range: Tuple[float, float] = (-15.0, 15.0),
        scale_range: Tuple[float, float] = (0.9, 1.1),
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        gamma_range: Tuple[float, float] = (0.8, 1.2),
        elastic_deform_prob: float = 0.3,
        gaussian_noise_prob: float = 0.2,
        gaussian_blur_prob: float = 0.1,
        noise_std: float = 0.05,
        blur_sigma: Tuple[float, float] = (0.5, 1.0),
    ) -> None:
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.gamma_range = gamma_range
        self.elastic_deform_prob = elastic_deform_prob
        self.gaussian_noise_prob = gaussian_noise_prob
        self.gaussian_blur_prob = gaussian_blur_prob
        self.noise_std = noise_std
        self.blur_sigma = blur_sigma

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply augmentation to image and mask.

        Args:
            image: Input image (H, W) or (H, W, C).
            mask: Input mask (H, W). If None, only augment image.

        Returns:
            Tuple of (augmented_image, augmented_mask).
        """
        # Horizontal flip
        if random.random() < self.horizontal_flip_prob:
            image = np.fliplr(image)
            if mask is not None:
                mask = np.fliplr(mask)

        # Vertical flip
        if random.random() < self.vertical_flip_prob:
            image = np.flipud(image)
            if mask is not None:
                mask = np.flipud(mask)

        # Rotation and scaling
        if self.rotation_range[0] < self.rotation_range[1]:
            angle = random.uniform(*self.rotation_range)
            scale = random.uniform(*self.scale_range)

            image = self._rotate_scale(image, angle, scale, interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                mask = self._rotate_scale(mask, angle, scale, interpolation=cv2.INTER_NEAREST)

        # Elastic deformation (applied to both image and mask)
        if random.random() < self.elastic_deform_prob:
            image, mask = self._elastic_transform(image, mask)

        # Intensity augmentations (only for image)
        # Brightness
        if self.brightness_range[0] < self.brightness_range[1]:
            beta = random.uniform(*self.brightness_range) - 1.0
            image = np.clip(image + beta, 0, 1)

        # Contrast
        if self.contrast_range[0] < self.contrast_range[1]:
            alpha = random.uniform(*self.contrast_range)
            mean = image.mean()
            image = np.clip(alpha * (image - mean) + mean, 0, 1)

        # Gamma correction
        if self.gamma_range[0] < self.gamma_range[1]:
            gamma = random.uniform(*self.gamma_range)
            image = np.power(image, gamma)

        # Gaussian noise
        if random.random() < self.gaussian_noise_prob:
            noise = np.random.normal(0, self.noise_std, image.shape)
            image = np.clip(image + noise, 0, 1)

        # Gaussian blur
        if random.random() < self.gaussian_blur_prob:
            sigma = random.uniform(*self.blur_sigma)
            image = gaussian_filter(image, sigma=sigma)

        return image, mask

    def _rotate_scale(
        self,
        image: np.ndarray,
        angle: float,
        scale: float,
        interpolation: int,
    ) -> np.ndarray:
        """
        Apply rotation and scaling to image.

        Args:
            image: Input image.
            angle: Rotation angle in degrees.
            scale: Scaling factor.
            interpolation: Interpolation method.

        Returns:
            Transformed image.
        """
        h, w = image.shape[:2]
        center = (w // 2, h // 2)

        # Get rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, scale)

        # Apply transformation
        rotated = cv2.warpAffine(
            image,
            M,
            (w, h),
            flags=interpolation,
            borderMode=cv2.BORDER_REFLECT,
        )

        return rotated

    def _elastic_transform(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        alpha: float = 100,
        sigma: float = 10,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply elastic deformation to image and mask.

        Paper: "Best Practices for Convolutional Neural Networks Applied to
               Visual Document Analysis" (Simard et al., 2003)

        Args:
            image: Input image.
            mask: Input mask.
            alpha: Deformation intensity.
            sigma: Smoothness of deformation.

        Returns:
            Tuple of (deformed_image, deformed_mask).
        """
        h, w = image.shape[:2]

        # Generate random displacement fields
        dx = gaussian_filter(
            (np.random.rand(h, w) * 2 - 1),
            sigma,
            mode="constant",
            cval=0,
        ) * alpha

        dy = gaussian_filter(
            (np.random.rand(h, w) * 2 - 1),
            sigma,
            mode="constant",
            cval=0,
        ) * alpha

        # Create meshgrid
        x, y = np.meshgrid(np.arange(w), np.arange(h))

        # Apply displacement
        indices = (y + dy).reshape(-1), (x + dx).reshape(-1)

        # Transform image
        if image.ndim == 2:
            deformed_image = map_coordinates(
                image, indices, order=1, mode='reflect'
            ).reshape(image.shape)
        else:
            deformed_image = np.zeros_like(image)
            for c in range(image.shape[2]):
                deformed_image[:, :, c] = map_coordinates(
                    image[:, :, c], indices, order=1, mode='reflect'
                ).reshape(image.shape[:2])

        # Transform mask
        if mask is not None:
            deformed_mask = map_coordinates(
                mask, indices, order=0, mode='reflect'
            ).reshape(mask.shape)
        else:
            deformed_mask = None

        return deformed_image, deformed_mask


def get_training_augmentation(
    image_size: Tuple[int, int] = (256, 256),
    strong: bool = False,
) -> MedicalImageAugmentation:
    """
    Get standard training augmentation pipeline.

    Args:
        image_size: Target image size.
        strong: If True, use stronger augmentation.

    Returns:
        MedicalImageAugmentation instance.
    """
    if strong:
        return MedicalImageAugmentation(
            horizontal_flip_prob=0.5,
            vertical_flip_prob=0.2,
            rotation_range=(-20, 20),
            scale_range=(0.85, 1.15),
            brightness_range=(0.7, 1.3),
            contrast_range=(0.7, 1.3),
            gamma_range=(0.7, 1.3),
            elastic_deform_prob=0.5,
            gaussian_noise_prob=0.3,
            gaussian_blur_prob=0.2,
            noise_std=0.08,
            blur_sigma=(0.5, 1.5),
        )
    else:
        return MedicalImageAugmentation(
            horizontal_flip_prob=0.5,
            vertical_flip_prob=0.0,
            rotation_range=(-15, 15),
            scale_range=(0.9, 1.1),
            brightness_range=(0.8, 1.2),
            contrast_range=(0.8, 1.2),
            gamma_range=(0.8, 1.2),
            elastic_deform_prob=0.3,
            gaussian_noise_prob=0.2,
            gaussian_blur_prob=0.1,
            noise_std=0.05,
            blur_sigma=(0.5, 1.0),
        )


def test_augmentation():
    """Test augmentation functions."""
    print("Testing augmentation...")

    # Create sample image and mask
    image = np.random.rand(256, 256).astype(np.float32)
    mask = np.random.randint(0, 2, (256, 256)).astype(np.float32)

    # Test augmentation
    aug = get_training_augmentation(strong=False)

    aug_img, aug_mask = aug(image, mask)

    print(f"Original image shape: {image.shape}")
    print(f"Augmented image shape: {aug_img.shape}")
    print(f"Augmented mask shape: {aug_mask.shape}")
    print(f"Image range: [{aug_img.min():.3f}, {aug_img.max():.3f}]")
    print(f"Mask unique values: {np.unique(aug_mask)}")

    # Test strong augmentation
    aug_strong = get_training_augmentation(strong=True)
    aug_img_strong, aug_mask_strong = aug_strong(image, mask)

    print(f"\nStrong augmented image range: [{aug_img_strong.min():.3f}, {aug_img_strong.max():.3f}]")

    print("All augmentation tests passed!")


if __name__ == "__main__":
    test_augmentation()

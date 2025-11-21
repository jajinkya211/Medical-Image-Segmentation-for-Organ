"""
Training utilities and trainers for medical image segmentation.

This module provides comprehensive training functionality including:
- Training loop with mixed precision
- Validation and metric computation
- Model checkpointing
- Learning rate scheduling
- Early stopping
"""

from .trainer import SegmentationTrainer

__all__ = ["SegmentationTrainer"]

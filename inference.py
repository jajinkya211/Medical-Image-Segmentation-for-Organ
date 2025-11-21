"""
Inference script for medical image segmentation.

This script performs inference on new medical images using a trained model.

Usage:
    python inference.py --checkpoint ./checkpoints/best_model.pth --input ./test_images --output ./predictions
"""

import argparse
from pathlib import Path
import torch
import numpy as np
import cv2
from tqdm import tqdm

from medical_segmentation.models import UNet, AttentionUNet, UNetPlusPlus
from medical_segmentation.data.preprocessing import MedicalImagePreprocessor
from medical_segmentation.utils import load_checkpoint, save_prediction_overlay


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Perform inference on medical images'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint',
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input image or directory of images',
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to save output predictions',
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
        '--threshold',
        type=float,
        default=0.5,
        help='Threshold for binary segmentation (default: 0.5)',
    )
    parser.add_argument(
        '--save_overlay',
        action='store_true',
        help='Save overlay of image and prediction',
    )
    parser.add_argument(
        '--save_probability',
        action='store_true',
        help='Save probability map instead of binary mask',
    )

    return parser.parse_args()


def create_model(args):
    """
    Create model based on arguments.

    IMPORTANT: For binary segmentation (e.g., brain tumor detection):
    - Use num_classes=1
    - Model outputs single channel: (N, 1, H, W)
    - Apply sigmoid for probabilities
    """
    model_kwargs = {
        'in_channels': 1,
        'num_classes': 1,  # Binary segmentation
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
def predict_image(
    model,
    image_path,
    preprocessor,
    device,
    threshold=0.5,
):
    """
    Predict segmentation mask for a single image.

    Args:
        model: Trained model.
        image_path: Path to input image.
        preprocessor: Image preprocessor.
        device: Device to use.
        threshold: Threshold for binary segmentation.

    Returns:
        Tuple of (original_image, prediction_probability, prediction_binary).
    """
    model.eval()

    # Load image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # Store original size
    original_size = image.shape

    # Preprocess
    image_processed = preprocessor.preprocess_image(image.astype(np.float32))

    # Convert to tensor
    image_tensor = torch.from_numpy(image_processed).unsqueeze(0).unsqueeze(0).float()
    image_tensor = image_tensor.to(device)

    # Predict
    prediction = model(image_tensor)
    prediction_prob = torch.sigmoid(prediction)

    # Convert to numpy
    prediction_prob_np = prediction_prob.squeeze().cpu().numpy()

    # Resize back to original size
    prediction_prob_resized = cv2.resize(
        prediction_prob_np,
        (original_size[1], original_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    # Binary prediction
    prediction_binary = (prediction_prob_resized > threshold).astype(np.uint8) * 255

    return image, prediction_prob_resized, prediction_binary


def main():
    """Main inference function."""
    args = parse_args()

    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output)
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

    # Create preprocessor
    preprocessor = MedicalImagePreprocessor(
        target_size=tuple(args.image_size),
        normalization_method='percentile',
    )

    # Get input paths
    input_path = Path(args.input)

    if input_path.is_file():
        # Single image
        image_paths = [input_path]
    elif input_path.is_dir():
        # Directory of images
        image_paths = list(input_path.glob('*.png'))
        image_paths.extend(list(input_path.glob('*.jpg')))
        image_paths.extend(list(input_path.glob('*.jpeg')))
        image_paths.extend(list(input_path.glob('*.tif')))
    else:
        raise ValueError(f"Input path does not exist: {input_path}")

    if len(image_paths) == 0:
        raise ValueError(f"No images found in {input_path}")

    print(f"\nFound {len(image_paths)} image(s)")

    # Process images
    print(f"\nPerforming inference...")

    for image_path in tqdm(image_paths):
        try:
            # Predict
            original_image, prediction_prob, prediction_binary = predict_image(
                model=model,
                image_path=image_path,
                preprocessor=preprocessor,
                device=device,
                threshold=args.threshold,
            )

            # Save results
            image_name = image_path.stem

            # Save binary mask
            mask_path = output_dir / f'{image_name}_mask.png'
            cv2.imwrite(str(mask_path), prediction_binary)

            # Save probability map if requested
            if args.save_probability:
                prob_path = output_dir / f'{image_name}_probability.png'
                prob_vis = (prediction_prob * 255).astype(np.uint8)
                cv2.imwrite(str(prob_path), prob_vis)

            # Save overlay if requested
            if args.save_overlay:
                overlay_path = output_dir / f'{image_name}_overlay.png'

                # Create overlay
                from medical_segmentation.utils.visualization import save_prediction_overlay

                save_prediction_overlay(
                    image=original_image / 255.0 if original_image.max() > 1 else original_image,
                    prediction=prediction_prob,
                    save_path=str(overlay_path),
                    alpha=0.5,
                )

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue

    print(f"\nInference completed successfully!")
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()

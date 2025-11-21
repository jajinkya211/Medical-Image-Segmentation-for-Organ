"""
U-Net architecture for medical image segmentation.

Paper: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
Authors: Ronneberger et al., 2015
URL: https://arxiv.org/abs/1505.04597

The U-Net architecture consists of:
1. Encoder (contracting path): Captures context through downsampling
2. Bottleneck: Deepest layer with highest-level features
3. Decoder (expanding path): Enables precise localization through upsampling
4. Skip connections: Combine low-level and high-level features
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Double convolution block used as building block in U-Net.

    Architecture:
        Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU

    This is the basic building block used in both encoder and decoder paths.
    Each convolution uses 3x3 kernel with padding=1 to preserve spatial dimensions.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        mid_channels: Number of channels in intermediate layer. If None, uses out_channels.

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int = None,
    ) -> None:
        super(DoubleConv, self).__init__()

        if mid_channels is None:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                mid_channels,
                kernel_size=3,
                padding=1,
                bias=False,  # BatchNorm handles bias
            ),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                mid_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through double convolution block.

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            Output tensor of shape (N, out_channels, H, W).
        """
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downsampling block in encoder path.

    Architecture:
        MaxPool2d → DoubleConv

    Reduces spatial dimensions by 2x while increasing feature channels.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H/2, W/2)
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super(Down, self).__init__()

        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through downsampling block.

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            Output tensor of shape (N, out_channels, H/2, W/2).
        """
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upsampling block in decoder path.

    Architecture:
        ConvTranspose2d/Upsample → Concatenate with skip connection → DoubleConv

    Increases spatial dimensions by 2x while decreasing feature channels.
    Combines upsampled features with corresponding encoder features via skip connections.

    Args:
        in_channels: Number of input channels (from previous decoder layer).
        out_channels: Number of output channels.
        bilinear: If True, use bilinear upsampling. If False, use transposed convolution.

    Shape:
        - Input: (N, in_channels, H, W)
        - Skip: (N, in_channels, H*2, W*2)
        - Output: (N, out_channels, H*2, W*2)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = False,
    ) -> None:
        super(Up, self).__init__()

        # Upsampling method
        if bilinear:
            # Bilinear upsampling + 1x1 conv to reduce channels
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # Transposed convolution (learnable upsampling)
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2,
            )
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through upsampling block.

        Args:
            x1: Input tensor from previous decoder layer (N, in_channels, H, W).
            x2: Skip connection from encoder (N, in_channels//2, H*2, W*2).

        Returns:
            Output tensor of shape (N, out_channels, H*2, W*2).
        """
        # Upsample x1
        x1 = self.up(x1)

        # Handle size mismatch due to odd input dimensions
        # Input size: (N, C, H, W)
        # Skip size: (N, C, H', W')
        diff_h = x2.size(2) - x1.size(2)
        diff_w = x2.size(3) - x1.size(3)

        # Pad x1 to match x2 size
        x1 = F.pad(
            x1,
            [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2],
        )

        # Concatenate along channel dimension
        x = torch.cat([x2, x1], dim=1)

        # Apply double convolution
        return self.conv(x)


class OutConv(nn.Module):
    """
    Final output convolution layer.

    Simple 1x1 convolution to map features to desired number of classes.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels (classes).

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H, W)
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super(OutConv, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through output convolution.

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            Output tensor of shape (N, out_channels, H, W).
        """
        return self.conv(x)


class UNet(nn.Module):
    """
    Standard U-Net architecture for medical image segmentation.

    Paper: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical
           Image Segmentation", MICCAI 2015.

    Architecture overview:
        - Symmetric encoder-decoder structure
        - Encoder: 4 downsampling blocks (spatial resolution /2, channels *2)
        - Bottleneck: Deepest layer with highest-level features
        - Decoder: 4 upsampling blocks (spatial resolution *2, channels /2)
        - Skip connections: Concatenate encoder features to decoder
        - Output: 1x1 convolution to map to number of classes

    Key features:
        - Fully convolutional (no dense layers)
        - Skip connections preserve spatial information
        - Works well with small datasets when combined with augmentation
        - Symmetric architecture makes it easy to understand and modify

    IMPORTANT - num_classes parameter:

        For BINARY segmentation with binary masks (0 and 1):
        - Use num_classes=1
        - Output shape: (N, 1, H, W)
        - Apply sigmoid activation
        - Example: Brain tumor segmentation with .tif masks

        For MULTI-CLASS segmentation (3+ classes):
        - Use num_classes=number of classes (e.g., 3 for background, liver, tumor)
        - Output shape: (N, num_classes, H, W)
        - Apply softmax activation
        - Masks should contain class indices (0, 1, 2, ...)

    Args:
        in_channels: Number of input channels (1 for grayscale, 3 for RGB).
        num_classes: Number of output classes (use 1 for binary, 2+ for multi-class).
        features: List of feature channels for each encoder level.
        bilinear: If True, use bilinear upsampling instead of transposed convolutions.

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, num_classes, H, W)

    Example (Binary Segmentation):
        >>> model = UNet(in_channels=1, num_classes=1, features=[64, 128, 256, 512])
        >>> x = torch.randn(4, 1, 256, 256)
        >>> output = model(x)
        >>> print(output.shape)  # (4, 1, 256, 256)
        >>> # Apply sigmoid for probabilities
        >>> prob = torch.sigmoid(output)

    Example (Multi-Class Segmentation):
        >>> model = UNet(in_channels=1, num_classes=3, features=[64, 128, 256, 512])
        >>> x = torch.randn(4, 1, 256, 256)
        >>> output = model(x)
        >>> print(output.shape)  # (4, 3, 256, 256)
        >>> # Apply softmax for probabilities
        >>> prob = torch.softmax(output, dim=1)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,  # Default to 1 for binary segmentation
        features: List[int] = None,
        bilinear: bool = False,
    ) -> None:
        super(UNet, self).__init__()

        if features is None:
            features = [64, 128, 256, 512]

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.features = features
        self.bilinear = bilinear

        # Initial convolution (no downsampling)
        self.inc = DoubleConv(in_channels, features[0])

        # Encoder (downsampling path)
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])

        # Bottleneck
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[3] * 2 // factor)

        # Decoder (upsampling path)
        self.up1 = Up(features[3] * 2, features[3] // factor, bilinear)
        self.up2 = Up(features[3], features[2] // factor, bilinear)
        self.up3 = Up(features[2], features[1] // factor, bilinear)
        self.up4 = Up(features[1], features[0], bilinear)

        # Output layer
        self.outc = OutConv(features[0], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through U-Net.

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            Output tensor of shape (N, num_classes, H, W).
            Raw logits (not probabilities). Apply sigmoid/softmax as needed.
        """
        # Encoder path with skip connections
        x1 = self.inc(x)  # First level: no downsampling
        x2 = self.down1(x1)  # 1/2 resolution
        x3 = self.down2(x2)  # 1/4 resolution
        x4 = self.down3(x3)  # 1/8 resolution
        x5 = self.down4(x4)  # 1/16 resolution (bottleneck)

        # Decoder path with skip connections
        x = self.up1(x5, x4)  # 1/8 resolution
        x = self.up2(x, x3)  # 1/4 resolution
        x = self.up3(x, x2)  # 1/2 resolution
        x = self.up4(x, x1)  # Full resolution

        # Output layer
        logits = self.outc(x)

        return logits

    def get_num_params(self) -> int:
        """
        Get total number of trainable parameters.

        Returns:
            Total number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_unet():
    """Test function for U-Net architecture."""
    # Test with different input sizes
    model = UNet(in_channels=1, num_classes=2, features=[64, 128, 256, 512])

    print(f"Total parameters: {model.get_num_params():,}")

    # Test forward pass
    x = torch.randn(2, 1, 256, 256)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    assert output.shape == (2, 2, 256, 256), "Output shape mismatch!"
    print("U-Net test passed!")


if __name__ == "__main__":
    test_unet()

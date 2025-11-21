"""
Attention U-Net architecture for medical image segmentation.

Paper: "Attention U-Net: Learning Where to Look for the Pancreas"
Authors: Oktay et al., 2018
URL: https://arxiv.org/abs/1804.03999

The Attention U-Net improves upon standard U-Net by incorporating attention gates
that automatically learn to focus on target structures of varying shapes and sizes.
This is particularly useful when segmenting small objects or handling background clutter.

Key improvements over U-Net:
1. Attention gates filter skip connections
2. Suppresses irrelevant regions in feature maps
3. Highlights salient features useful for specific task
4. Improves performance on small/ambiguous structures
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import DoubleConv, Down, OutConv


class AttentionGate(nn.Module):
    """
    Attention gate module for Attention U-Net.

    The attention gate takes two inputs:
    1. Gate signal (g): From coarser scale (decoder path)
    2. Skip connection (x): From encoder path

    It learns attention coefficients that highlight salient features
    while suppressing less relevant regions.

    Mathematical formulation:
        1. Combine gate and skip: ψ = σ(W_g * g + W_x * x)
        2. Compute attention: α = sigmoid(ψ)
        3. Apply attention: output = α * x

    Args:
        in_channels: Number of channels in skip connection.
        gating_channels: Number of channels in gate signal.
        inter_channels: Number of intermediate channels (default: in_channels // 2).

    Shape:
        - Gate input: (N, gating_channels, H_g, W_g)
        - Skip input: (N, in_channels, H, W)
        - Output: (N, in_channels, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        gating_channels: int,
        inter_channels: int = None,
    ) -> None:
        super(AttentionGate, self).__init__()

        if inter_channels is None:
            inter_channels = in_channels // 2

        # Linear transformation for gate signal
        self.W_gate = nn.Sequential(
            nn.Conv2d(
                gating_channels,
                inter_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.BatchNorm2d(inter_channels),
        )

        # Linear transformation for skip connection
        self.W_skip = nn.Sequential(
            nn.Conv2d(
                in_channels,
                inter_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.BatchNorm2d(inter_channels),
        )

        # Final 1x1 convolution to get attention coefficients
        self.psi = nn.Sequential(
            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through attention gate.

        Args:
            gate: Gate signal from decoder path (N, gating_channels, H_g, W_g).
            skip: Skip connection from encoder (N, in_channels, H, W).

        Returns:
            Attention-weighted skip connection (N, in_channels, H, W).
        """
        # Transform gate and skip
        g1 = self.W_gate(gate)
        x1 = self.W_skip(skip)

        # Upsample gate signal if spatial dimensions don't match
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(
                g1,
                size=x1.shape[2:],
                mode="bilinear",
                align_corners=True,
            )

        # Combine and apply ReLU
        psi = self.relu(g1 + x1)

        # Get attention coefficients
        attention = self.psi(psi)

        # Apply attention to skip connection
        return skip * attention


class AttentionUp(nn.Module):
    """
    Upsampling block with attention gate for Attention U-Net.

    Architecture:
        1. Upsample decoder features
        2. Apply attention gate to skip connection
        3. Concatenate upsampled features with attention-weighted skip
        4. Apply double convolution

    Args:
        in_channels: Number of input channels from decoder.
        out_channels: Number of output channels.
        bilinear: If True, use bilinear upsampling. If False, use transposed conv.

    Shape:
        - Decoder input: (N, in_channels, H, W)
        - Skip input: (N, in_channels, H*2, W*2)
        - Output: (N, out_channels, H*2, W*2)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = False,
    ) -> None:
        super(AttentionUp, self).__init__()

        # Upsampling
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2,
            )
            self.conv = DoubleConv(in_channels, out_channels)

        # Attention gate
        self.attention = AttentionGate(
            in_channels=in_channels // 2,
            gating_channels=in_channels // 2,
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through attention upsampling block.

        Args:
            x1: Decoder features (N, in_channels, H, W).
            x2: Skip connection from encoder (N, in_channels//2, H*2, W*2).

        Returns:
            Upsampled and combined features (N, out_channels, H*2, W*2).
        """
        # Upsample decoder features
        x1 = self.up(x1)

        # Apply attention gate to skip connection
        x2_attended = self.attention(gate=x1, skip=x2)

        # Handle potential size mismatch
        diff_h = x2_attended.size(2) - x1.size(2)
        diff_w = x2_attended.size(3) - x1.size(3)

        x1 = F.pad(
            x1,
            [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2],
        )

        # Concatenate along channel dimension
        x = torch.cat([x2_attended, x1], dim=1)

        # Apply convolution
        return self.conv(x)


class AttentionUNet(nn.Module):
    """
    Attention U-Net for medical image segmentation.

    Paper: Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas",
           MIDL 2018.

    This architecture extends U-Net with attention gates that automatically learn
    to focus on target structures, improving segmentation of small objects and
    suppressing irrelevant background features.

    Key features:
        - Attention gates before skip connections
        - Learns to focus on relevant features
        - Better performance on small/ambiguous structures
        - Maintains U-Net's symmetric encoder-decoder structure

    Use cases:
        - Small target organs (pancreas, tumors)
        - Images with significant background clutter
        - Tasks requiring precise boundary delineation

    Args:
        in_channels: Number of input channels (1 for grayscale, 3 for RGB).
        num_classes: Number of output classes.
        features: List of feature channels for each encoder level.
        bilinear: If True, use bilinear upsampling. If False, use transposed conv.

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, num_classes, H, W)

    Example:
        >>> model = AttentionUNet(in_channels=1, num_classes=2, features=[64, 128, 256, 512])
        >>> x = torch.randn(4, 1, 256, 256)
        >>> output = model(x)
        >>> print(output.shape)  # (4, 2, 256, 256)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        features: List[int] = None,
        bilinear: bool = False,
    ) -> None:
        super(AttentionUNet, self).__init__()

        if features is None:
            features = [64, 128, 256, 512]

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.features = features
        self.bilinear = bilinear

        # Initial convolution
        self.inc = DoubleConv(in_channels, features[0])

        # Encoder (same as U-Net)
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])

        # Bottleneck
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[3] * 2 // factor)

        # Decoder with attention gates
        self.up1 = AttentionUp(features[3] * 2, features[3] // factor, bilinear)
        self.up2 = AttentionUp(features[3], features[2] // factor, bilinear)
        self.up3 = AttentionUp(features[2], features[1] // factor, bilinear)
        self.up4 = AttentionUp(features[1], features[0], bilinear)

        # Output layer
        self.outc = OutConv(features[0], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Attention U-Net.

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            Output tensor of shape (N, num_classes, H, W).
            Raw logits (not probabilities). Apply sigmoid/softmax as needed.
        """
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder path with attention
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output
        logits = self.outc(x)

        return logits

    def get_num_params(self) -> int:
        """
        Get total number of trainable parameters.

        Returns:
            Total number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_attention_unet():
    """Test function for Attention U-Net architecture."""
    model = AttentionUNet(in_channels=1, num_classes=2, features=[64, 128, 256, 512])

    print(f"Total parameters: {model.get_num_params():,}")

    # Test forward pass
    x = torch.randn(2, 1, 256, 256)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    assert output.shape == (2, 2, 256, 256), "Output shape mismatch!"
    print("Attention U-Net test passed!")


if __name__ == "__main__":
    test_attention_unet()

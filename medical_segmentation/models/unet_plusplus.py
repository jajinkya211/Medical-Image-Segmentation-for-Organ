"""
U-Net++ (UNet++) architecture for medical image segmentation.

Paper: "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"
Authors: Zhou et al., 2018
URL: https://arxiv.org/abs/1807.10165

U-Net++ improves upon U-Net by:
1. Nested skip pathways that reduce semantic gap between encoder and decoder
2. Dense skip connections for better gradient flow
3. Deep supervision for better optimization
4. Ability to prune the architecture for faster inference

Key improvements:
- Nested dense skip connections bridge semantic gap
- Multiple segmentation outputs at different depths
- Better feature propagation and gradient flow
- Can trade off speed vs accuracy by pruning
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import DoubleConv


class NestedBlock(nn.Module):
    """
    Nested convolution block for U-Net++.

    This block takes multiple inputs from previous layers and combines them
    before applying double convolution. This creates dense connections.

    Args:
        in_channels_list: List of input channel counts from different paths.
        out_channels: Number of output channels.

    Shape:
        - Inputs: List of tensors with shapes [(N, C1, H, W), (N, C2, H, W), ...]
        - Output: (N, out_channels, H, W)
    """

    def __init__(self, in_channels_list: List[int], out_channels: int) -> None:
        super(NestedBlock, self).__init__()

        total_in_channels = sum(in_channels_list)
        self.conv = DoubleConv(total_in_channels, out_channels)

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through nested block.

        Args:
            inputs: List of input tensors from different paths.

        Returns:
            Combined and convolved output tensor.
        """
        # Concatenate all inputs along channel dimension
        x = torch.cat(inputs, dim=1)
        return self.conv(x)


class UNetPlusPlus(nn.Module):
    """
    U-Net++ architecture with nested skip pathways.

    Paper: Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image
           Segmentation", DLMIA 2018.

    Architecture overview:
        - Nested U-Net structure with dense skip connections
        - Skip pathways at multiple levels reduce semantic gap
        - Deep supervision enables model pruning
        - Better gradient flow through dense connections

    The architecture creates a nested structure where each node receives inputs
    from multiple paths:
        X^{i,j} = H(X^{i,j-1}, Up(X^{i+1,j-1}), X^{i,0}, ..., X^{i,j-1})

    where:
        - i: depth level (0 = shallow, 4 = deep)
        - j: horizontal position along skip pathway
        - H: convolution operation
        - Up: upsampling operation

    Args:
        in_channels: Number of input channels (1 for grayscale, 3 for RGB).
        num_classes: Number of output classes.
        features: List of feature channels for each depth level.
        deep_supervision: If True, enable deep supervision with multiple outputs.
        bilinear: If True, use bilinear upsampling. If False, use transposed conv.

    Shape:
        - Input: (N, in_channels, H, W)
        - Output (single): (N, num_classes, H, W)
        - Output (deep supervision): List of 4 tensors, each (N, num_classes, H, W)

    Example:
        >>> model = UNetPlusPlus(in_channels=1, num_classes=2, features=[32, 64, 128, 256, 512])
        >>> x = torch.randn(2, 1, 256, 256)
        >>> output = model(x)
        >>> print(output.shape)  # (2, 2, 256, 256)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        features: List[int] = None,
        deep_supervision: bool = False,
        bilinear: bool = False,
    ) -> None:
        super(UNetPlusPlus, self).__init__()

        if features is None:
            features = [32, 64, 128, 256, 512]

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.features = features
        self.deep_supervision = deep_supervision
        self.bilinear = bilinear

        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Upsampling
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            # We'll use different upsampling for each level
            pass

        # Encoder columns (X^{i,0})
        self.conv0_0 = DoubleConv(in_channels, features[0])
        self.conv1_0 = DoubleConv(features[0], features[1])
        self.conv2_0 = DoubleConv(features[1], features[2])
        self.conv3_0 = DoubleConv(features[2], features[3])
        self.conv4_0 = DoubleConv(features[3], features[4])

        # Nested skip pathway nodes
        # Level 1
        self.conv0_1 = NestedBlock([features[0], features[1]], features[0])
        self.conv1_1 = NestedBlock([features[1], features[2]], features[1])
        self.conv2_1 = NestedBlock([features[2], features[3]], features[2])
        self.conv3_1 = NestedBlock([features[3], features[4]], features[3])

        # Level 2
        self.conv0_2 = NestedBlock([features[0], features[0], features[1]], features[0])
        self.conv1_2 = NestedBlock([features[1], features[1], features[2]], features[1])
        self.conv2_2 = NestedBlock([features[2], features[2], features[3]], features[2])

        # Level 3
        self.conv0_3 = NestedBlock(
            [features[0], features[0], features[0], features[1]], features[0]
        )
        self.conv1_3 = NestedBlock(
            [features[1], features[1], features[1], features[2]], features[1]
        )

        # Level 4
        self.conv0_4 = NestedBlock(
            [features[0], features[0], features[0], features[0], features[1]],
            features[0],
        )

        # Upsampling operations
        if not bilinear:
            self.up1_0 = nn.ConvTranspose2d(features[1], features[1], 2, stride=2)
            self.up2_0 = nn.ConvTranspose2d(features[2], features[2], 2, stride=2)
            self.up3_0 = nn.ConvTranspose2d(features[3], features[3], 2, stride=2)
            self.up4_0 = nn.ConvTranspose2d(features[4], features[4], 2, stride=2)

            self.up1_1 = nn.ConvTranspose2d(features[1], features[1], 2, stride=2)
            self.up2_1 = nn.ConvTranspose2d(features[2], features[2], 2, stride=2)
            self.up3_1 = nn.ConvTranspose2d(features[3], features[3], 2, stride=2)

            self.up1_2 = nn.ConvTranspose2d(features[1], features[1], 2, stride=2)
            self.up2_2 = nn.ConvTranspose2d(features[2], features[2], 2, stride=2)

            self.up1_3 = nn.ConvTranspose2d(features[1], features[1], 2, stride=2)

        # Final convolutions for deep supervision
        if self.deep_supervision:
            self.final1 = nn.Conv2d(features[0], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d(features[0], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d(features[0], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d(features[0], num_classes, kernel_size=1)
        else:
            self.final = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def _upsample(self, x: torch.Tensor, skip: torch.Tensor, up_layer=None) -> torch.Tensor:
        """
        Upsample and match spatial dimensions with skip connection.

        Args:
            x: Input tensor to upsample.
            skip: Skip connection for size reference.
            up_layer: Upsampling layer (if not using bilinear).

        Returns:
            Upsampled tensor matching skip dimensions.
        """
        if self.bilinear:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        else:
            x = up_layer(x)
            # Handle size mismatch
            diff_h = skip.size(2) - x.size(2)
            diff_w = skip.size(3) - x.size(3)
            x = F.pad(
                x,
                [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2],
            )
        return x

    def forward(self, x: torch.Tensor):
        """
        Forward pass through U-Net++.

        The nested structure processes features through multiple pathways:
        - Encoder path: X^{i,0} for i in [0, 4]
        - Nested paths: X^{i,j} for various i, j combinations

        Args:
            x: Input tensor of shape (N, in_channels, H, W).

        Returns:
            If deep_supervision=False:
                Output tensor of shape (N, num_classes, H, W)
            If deep_supervision=True:
                List of 4 outputs, each (N, num_classes, H, W)
                Ordered from deepest to shallowest supervision
        """
        # Encoder: X^{i,0}
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        # Column 1: X^{i,1}
        x3_1 = self.conv3_1(
            [x3_0, self._upsample(x4_0, x3_0, getattr(self, "up4_0", None))]
        )
        x2_1 = self.conv2_1(
            [x2_0, self._upsample(x3_1, x2_0, getattr(self, "up3_1", None))]
        )
        x1_1 = self.conv1_1(
            [x1_0, self._upsample(x2_1, x1_0, getattr(self, "up2_1", None))]
        )
        x0_1 = self.conv0_1(
            [x0_0, self._upsample(x1_1, x0_0, getattr(self, "up1_1", None))]
        )

        # Column 2: X^{i,2}
        x2_2 = self.conv2_2(
            [x2_0, x2_1, self._upsample(x3_1, x2_0, getattr(self, "up3_0", None))]
        )
        x1_2 = self.conv1_2(
            [x1_0, x1_1, self._upsample(x2_2, x1_0, getattr(self, "up2_2", None))]
        )
        x0_2 = self.conv0_2(
            [x0_0, x0_1, self._upsample(x1_2, x0_0, getattr(self, "up1_2", None))]
        )

        # Column 3: X^{i,3}
        x1_3 = self.conv1_3(
            [x1_0, x1_1, x1_2, self._upsample(x2_2, x1_0, getattr(self, "up2_0", None))]
        )
        x0_3 = self.conv0_3(
            [x0_0, x0_1, x0_2, self._upsample(x1_3, x0_0, getattr(self, "up1_3", None))]
        )

        # Column 4: X^{0,4}
        x0_4 = self.conv0_4(
            [
                x0_0,
                x0_1,
                x0_2,
                x0_3,
                self._upsample(x1_3, x0_0, getattr(self, "up1_0", None)),
            ]
        )

        # Output
        if self.deep_supervision:
            # Return multiple outputs for deep supervision
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            output4 = self.final4(x0_4)
            return [output1, output2, output3, output4]
        else:
            # Return only the final output
            return self.final(x0_4)

    def get_num_params(self) -> int:
        """
        Get total number of trainable parameters.

        Returns:
            Total number of parameters in the model.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_unet_plusplus():
    """Test function for U-Net++ architecture."""
    # Test without deep supervision
    model = UNetPlusPlus(
        in_channels=1,
        num_classes=2,
        features=[32, 64, 128, 256, 512],
        deep_supervision=False,
    )

    print(f"Total parameters: {model.get_num_params():,}")

    x = torch.randn(2, 1, 256, 256)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    assert output.shape == (2, 2, 256, 256), "Output shape mismatch!"

    # Test with deep supervision
    model_ds = UNetPlusPlus(
        in_channels=1,
        num_classes=2,
        features=[32, 64, 128, 256, 512],
        deep_supervision=True,
    )

    outputs = model_ds(x)
    print(f"\nDeep supervision outputs: {len(outputs)}")
    for i, out in enumerate(outputs):
        print(f"  Output {i+1} shape: {out.shape}")
        assert out.shape == (2, 2, 256, 256), f"Output {i+1} shape mismatch!"

    print("U-Net++ test passed!")


if __name__ == "__main__":
    test_unet_plusplus()

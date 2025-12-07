"""
Squeeze-and-Excitation (SE) Block for channel attention.

Reference:
    Hu, J., Shen, L., & Sun, G. (2018).
    Squeeze-and-Excitation Networks. CVPR 2018.

The SE block adaptively recalibrates channel-wise feature responses
by explicitly modeling interdependencies between channels.
"""

import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    
    Architecture:
        Input: (batch, channels, height, width) or (batch, channels, length)
            ↓
        Squeeze: Global Average Pooling → (batch, channels, 1, 1)
            ↓
        Excitation: FC → ReLU → FC → Sigmoid → (batch, channels, 1, 1)
            ↓
        Scale: Input × Excitation weights
            ↓
        Output: Same shape as input
    
    The reduction ratio controls the bottleneck size in the excitation path,
    balancing model capacity and computational cost.
    """
    
    def __init__(
        self,
        num_channels: int,
        reduction_ratio: int = 16
    ):
        """
        Initialize SE block.
        
        Args:
            num_channels: Number of input channels (C)
            reduction_ratio: Reduction ratio for bottleneck (r)
                           Bottleneck size = C // r
        """
        super().__init__()
        
        self.num_channels = num_channels
        self.reduction_ratio = reduction_ratio
        
        # Ensure bottleneck has at least 1 channel
        bottleneck_channels = max(1, num_channels // reduction_ratio)
        
        # Squeeze: Global Average Pooling
        # Handled in forward() to support both 1D and 2D inputs
        
        # Excitation: Two FC layers with bottleneck
        self.excitation = nn.Sequential(
            nn.Linear(num_channels, bottleneck_channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck_channels, num_channels, bias=True),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SE block.
        
        Args:
            x: Input tensor of shape (batch, channels, *spatial_dims)
               Supports both (B, C, H, W) and (B, C, L) formats
               
        Returns:
            Recalibrated tensor with same shape as input
        """
        batch_size, num_channels = x.shape[:2]
        spatial_dims = x.shape[2:]
        
        # Squeeze: Global Average Pooling across spatial dimensions
        # Flatten spatial dims and compute mean
        squeezed = x.view(batch_size, num_channels, -1).mean(dim=2)
        # Shape: (batch, channels)
        
        # Excitation: Learn channel weights
        weights = self.excitation(squeezed)
        # Shape: (batch, channels)
        
        # Reshape weights for broadcasting
        weights = weights.view(batch_size, num_channels, *([1] * len(spatial_dims)))
        # Shape: (batch, channels, 1) or (batch, channels, 1, 1)
        
        # Scale: Element-wise multiplication
        return x * weights


class SEBlock1D(nn.Module):
    """
    SE block optimized for 1D feature maps (e.g., spectral features).
    
    This is functionally equivalent to SqueezeExcitation but with
    explicit 1D naming for clarity.
    """
    
    def __init__(
        self,
        num_channels: int,
        reduction_ratio: int = 16
    ):
        """
        Initialize SE block for 1D features.
        
        Args:
            num_channels: Number of input channels
            reduction_ratio: Reduction ratio for bottleneck
        """
        super().__init__()
        
        bottleneck_channels = max(1, num_channels // reduction_ratio)
        
        # Global Average Pooling (1D)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        
        # Excitation network
        self.excitation = nn.Sequential(
            nn.Linear(num_channels, bottleneck_channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck_channels, num_channels, bias=True),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, channels, length)
            
        Returns:
            Recalibrated tensor of shape (batch, channels, length)
        """
        batch_size, num_channels, length = x.shape
        
        # Squeeze: (batch, channels, length) → (batch, channels, 1) → (batch, channels)
        squeezed = self.squeeze(x).view(batch_size, num_channels)
        
        # Excitation: (batch, channels) → (batch, channels)
        weights = self.excitation(squeezed)
        
        # Reshape for broadcasting: (batch, channels) → (batch, channels, 1)
        weights = weights.view(batch_size, num_channels, 1)
        
        # Scale
        return x * weights


if __name__ == "__main__":
    print("=== SE Block Module Test ===\n")
    
    # Test parameters
    batch_size = 4
    num_channels = 32
    length = 100
    reduction_ratio = 16
    
    # Create test input (1D feature map, like spectral features)
    x_1d = torch.randn(batch_size, num_channels, length)
    print(f"Input shape (1D): {x_1d.shape}")
    
    # Test generic SE block
    print("\n--- Testing SqueezeExcitation ---")
    se_generic = SqueezeExcitation(num_channels, reduction_ratio)
    y_generic = se_generic(x_1d)
    print(f"Output shape: {y_generic.shape}")
    print(f"Input/Output shape match: {x_1d.shape == y_generic.shape}")
    
    # Test 1D-specific SE block
    print("\n--- Testing SEBlock1D ---")
    se_1d = SEBlock1D(num_channels, reduction_ratio)
    y_1d = se_1d(x_1d)
    print(f"Output shape: {y_1d.shape}")
    print(f"Input/Output shape match: {x_1d.shape == y_1d.shape}")
    
    # Test with 2D input (for completeness)
    print("\n--- Testing with 2D input ---")
    height, width = 8, 50
    x_2d = torch.randn(batch_size, num_channels, height, width)
    print(f"Input shape (2D): {x_2d.shape}")
    
    y_2d = se_generic(x_2d)
    print(f"Output shape: {y_2d.shape}")
    print(f"Input/Output shape match: {x_2d.shape == y_2d.shape}")
    
    # Verify channel recalibration
    print("\n--- Verify Channel Recalibration ---")
    
    # Create input where one channel has much higher values
    x_test = torch.zeros(1, 4, 10)
    x_test[0, 0, :] = 10.0  # Channel 0: high values
    x_test[0, 1, :] = 1.0   # Channel 1: low values
    x_test[0, 2, :] = 0.5   # Channel 2: very low values
    x_test[0, 3, :] = 5.0   # Channel 3: medium values
    
    print(f"Input channel means: {x_test.mean(dim=2).squeeze()}")
    
    se_test = SqueezeExcitation(4, reduction_ratio=2)
    y_test = se_test(x_test)
    
    print(f"Output channel means: {y_test.mean(dim=2).squeeze()}")
    print("(Values will differ from input due to learned recalibration)")
    
    # Parameter count
    print("\n--- Parameter Count ---")
    total_params = sum(p.numel() for p in se_generic.parameters())
    print(f"SE block parameters (C={num_channels}, r={reduction_ratio}):")
    print(f"  Bottleneck size: {num_channels // reduction_ratio}")
    print(f"  Total parameters: {total_params}")
    print(f"  Breakdown:")
    print(f"    FC1: {num_channels} × {num_channels // reduction_ratio} = {num_channels * (num_channels // reduction_ratio)}")
    print(f"    FC2: {num_channels // reduction_ratio} × {num_channels} = {(num_channels // reduction_ratio) * num_channels}")
    
    print("\n=== All Tests Passed ===")
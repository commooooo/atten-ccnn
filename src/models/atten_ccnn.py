"""
Attention-based Complex Spectrum CNN (atten-CCNN) for SSVEP classification.

This is the main model proposed in the paper, adding SE blocks to CCNN
for channel attention on convolutional feature maps.

Reference:
    Li, X., Yang, S., et al. (2024).
    A Convolutional Neural Network for SSVEP Identification by Using a Few-Channel EEG.
    Bioengineering, 11(6), 613.

Architecture:
    Input: (batch, num_channels, num_features)
        ↓
    Conv1: Spatial filtering, kernel [Nch × 1], 32 filters, valid padding
        ↓
    BatchNorm → ReLU → Dropout
        ↓
    ★ SE Block 1: Channel attention on conv1 feature maps
        ↓
    Conv2: Spectral filtering, kernel [1 × 20], 32 filters, same padding
        ↓
    BatchNorm → ReLU → Dropout
        ↓
    ★ SE Block 2: Channel attention on conv2 feature maps
        ↓
    Flatten → Dense(144) → ReLU → Dense(num_classes)
        ↓
    Output: (batch, num_classes)

Key Design (from paper):
    The SE block attention vector is computed from dropout-passed features,
    but applied to features BEFORE dropout. This retains original feature 
    information while using regularized features for attention computation.
"""

import torch
import torch.nn as nn
from typing import Tuple

try:
    from .se_block import SqueezeExcitation
except ImportError:
    from se_block import SqueezeExcitation


class AttentionBlock(nn.Module):
    """
    Attention block with the special connection scheme from the paper.
    
    The paper describes: "the key vector used for calculating the attention 
    vector is derived from the dropout-passed feature maps, while the feature 
    maps that do not undergo dropout are used to compute the final 
    attention-enhanced data."
    
    Architecture:
        Input (from BN+ReLU)
            ├──→ Dropout → SE Block → attention weights
            │                              ↓
            └──────────────────────→ × (multiply)
                                           ↓
                                    Attention-enhanced output
    """
    
    def __init__(
        self,
        num_channels: int,
        reduction_ratio: int = 16,
        dropout_rate: float = 0.25
    ):
        """
        Initialize attention block.
        
        Args:
            num_channels: Number of feature map channels
            reduction_ratio: SE block reduction ratio
            dropout_rate: Dropout probability
        """
        super().__init__()
        
        self.dropout = nn.Dropout(dropout_rate)
        self.se = SqueezeExcitation(num_channels, reduction_ratio)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with special connection scheme.
        
        Args:
            x: Input tensor (feature maps after BN+ReLU, before dropout)
            
        Returns:
            Attention-enhanced tensor
        """
        # Compute attention weights from dropout-regularized features
        x_dropped = self.dropout(x)
        
        # SE block computes and applies attention weights
        # But we want weights computed from x_dropped, applied to x
        # So we extract just the weights
        
        batch_size, num_channels = x.shape[:2]
        spatial_dims = x.shape[2:]
        
        # Squeeze: Global Average Pooling on dropped features
        squeezed = x_dropped.view(batch_size, num_channels, -1).mean(dim=2)
        
        # Excitation: compute attention weights
        weights = self.se.excitation(squeezed)
        
        # Reshape for broadcasting
        weights = weights.view(batch_size, num_channels, *([1] * len(spatial_dims)))
        
        # Apply weights to ORIGINAL features (not dropped)
        return x * weights


class AttenCCNN(nn.Module):
    """
    Attention-based Complex Spectrum CNN for SSVEP classification.
    
    Extends CCNN by adding SE attention blocks after each convolutional layer
    to adaptively recalibrate feature map channels.
    """
    
    def __init__(
        self,
        num_channels: int,
        num_features: int,
        num_classes: int,
        num_filters: int = 32,
        conv2_kernel_width: int = 20,
        fc_hidden_units: int = 144,
        dropout_rate: float = 0.25,
        se_reduction_ratio: int = 16
    ):
        """
        Initialize atten-CCNN.
        
        Args:
            num_channels: Number of EEG channels (Nch)
            num_features: Number of frequency features (Nsp)
            num_classes: Number of SSVEP targets
            num_filters: Number of filters in each conv layer (default: 32)
            conv2_kernel_width: Kernel width for Conv2 (default: 20)
            fc_hidden_units: Hidden units in first dense layer (default: 144)
            dropout_rate: Dropout probability (default: 0.25)
            se_reduction_ratio: Reduction ratio for SE blocks (default: 16)
        """
        super().__init__()
        
        self.num_channels = num_channels
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_filters = num_filters
        
        # ============ Conv Block 1: Spatial Filtering ============
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=num_filters,
            kernel_size=(num_channels, 1),
            padding=0  # valid
        )
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.relu1 = nn.ReLU(inplace=True)
        
        # ★ Attention Block 1 (includes dropout + SE with special connection)
        self.attn1 = AttentionBlock(num_filters, se_reduction_ratio, dropout_rate)
        
        # ============ Conv Block 2: Spectral Filtering ============
        self.conv2 = nn.Conv2d(
            in_channels=num_filters,
            out_channels=num_filters,
            kernel_size=(1, conv2_kernel_width),
            padding='same'  # preserves Nsp dimension
        )
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.relu2 = nn.ReLU(inplace=True)
        
        # ★ Attention Block 2
        self.attn2 = AttentionBlock(num_filters, se_reduction_ratio, dropout_rate)
        
        # ============ Classifier ============
        flatten_size = num_filters * num_features
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(flatten_size, fc_hidden_units)
        self.relu_fc = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(fc_hidden_units, num_classes)
        
        # Store for summary
        self.flatten_size = flatten_size
        self.fc_hidden_units = fc_hidden_units
        self.se_reduction_ratio = se_reduction_ratio
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, num_channels, num_features)
            
        Returns:
            Logits of shape (batch, num_classes)
        """
        # Add channel dimension: (batch, Nch, Nsp) → (batch, 1, Nch, Nsp)
        x = x.unsqueeze(1)
        
        # Conv Block 1 + Attention
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.attn1(x)  # SE attention with special dropout scheme
        
        # Conv Block 2 + Attention
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.attn2(x)
        
        # Classifier
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.fc_out(x)
        
        return x
    
    def get_feature_maps(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract intermediate feature maps for visualization.
        
        Args:
            x: Input tensor of shape (batch, num_channels, num_features)
            
        Returns:
            conv1_out: Features after Conv1 (before attention)
            attn1_out: Features after Attention Block 1
            conv2_out: Features after Conv2 (before attention)
            attn2_out: Features after Attention Block 2
        """
        x = x.unsqueeze(1)
        
        # Conv Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        conv1_out = x.clone()
        x = self.attn1(x)
        attn1_out = x.clone()
        
        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        conv2_out = x.clone()
        x = self.attn2(x)
        attn2_out = x.clone()
        
        return conv1_out, attn1_out, conv2_out, attn2_out
    
    def get_attention_weights(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract attention weights from both SE blocks.
        
        Useful for visualizing what channels the model focuses on.
        
        Args:
            x: Input tensor of shape (batch, num_channels, num_features)
            
        Returns:
            attn1_weights: Attention weights from SE Block 1, shape (batch, num_filters)
            attn2_weights: Attention weights from SE Block 2, shape (batch, num_filters)
        """
        x = x.unsqueeze(1)
        
        # Conv Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        # Get attention weights 1
        batch_size, num_channels = x.shape[:2]
        x_dropped = self.attn1.dropout(x)
        squeezed = x_dropped.view(batch_size, num_channels, -1).mean(dim=2)
        attn1_weights = self.attn1.se.excitation(squeezed)
        
        # Apply attention and continue
        weights1 = attn1_weights.view(batch_size, num_channels, 1, 1)
        x = x * weights1
        
        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        # Get attention weights 2
        x_dropped = self.attn2.dropout(x)
        squeezed = x_dropped.view(batch_size, num_channels, -1).mean(dim=2)
        attn2_weights = self.attn2.se.excitation(squeezed)
        
        return attn1_weights, attn2_weights


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: AttenCCNN):
    """Print model architecture summary."""
    print("=" * 65)
    print("atten-CCNN Model Summary (with SE Attention Blocks)")
    print("=" * 65)
    print(f"Input:  (batch, {model.num_channels}, {model.num_features})")
    print(f"Output: (batch, {model.num_classes})")
    print("-" * 65)
    print(f"Conv1:    kernel=({model.num_channels}, 1), filters={model.num_filters}, padding=valid")
    print(f"          → (batch, {model.num_filters}, 1, {model.num_features})")
    print(f"★ SE1:    reduction_ratio={model.se_reduction_ratio}")
    print(f"Conv2:    kernel=(1, 20), filters={model.num_filters}, padding=same")
    print(f"          → (batch, {model.num_filters}, 1, {model.num_features})")
    print(f"★ SE2:    reduction_ratio={model.se_reduction_ratio}")
    print(f"Flatten:  → (batch, {model.flatten_size})")
    print(f"FC1:      → (batch, {model.fc_hidden_units})")
    print(f"FC_out:   → (batch, {model.num_classes})")
    print("-" * 65)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print("=" * 65)


def compare_models(num_channels: int, num_features: int, num_classes: int):
    """Compare parameter counts between CCNN and atten-CCNN."""
    try:
        from .ccnn import CCNN
    except ImportError:
        from ccnn import CCNN
    
    ccnn = CCNN(num_channels, num_features, num_classes)
    atten_ccnn = AttenCCNN(num_channels, num_features, num_classes)
    
    ccnn_params = count_parameters(ccnn)
    atten_params = count_parameters(atten_ccnn)
    
    print("\n" + "=" * 50)
    print("Model Comparison: CCNN vs atten-CCNN")
    print("=" * 50)
    print(f"CCNN parameters:       {ccnn_params:,}")
    print(f"atten-CCNN parameters: {atten_params:,}")
    print(f"SE blocks overhead:    {atten_params - ccnn_params:,} ({(atten_params/ccnn_params - 1)*100:.2f}%)")
    print("=" * 50)


if __name__ == "__main__":
    print("=== atten-CCNN Model Test ===\n")
    
    # Configuration matching paper (3-channel, 12-class)
    num_channels = 3
    num_features = 594  # Complex spectrum: 297 freq bins × 2
    num_classes = 12
    
    # Create model
    model = AttenCCNN(
        num_channels=num_channels,
        num_features=num_features,
        num_classes=num_classes
    )
    
    print_model_summary(model)
    
    # Test forward pass
    print("\n--- Forward Pass Test ---")
    batch_size = 16
    x = torch.randn(batch_size, num_channels, num_features)
    print(f"Input shape: {x.shape}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"Output shape: {output.shape}")
    
    # Verify output
    probs = torch.softmax(output, dim=1)
    print(f"Softmax sum: {probs[0].sum().item():.4f} (should be 1.0)")
    
    # Test feature extraction
    print("\n--- Feature Map Test ---")
    conv1_out, attn1_out, conv2_out, attn2_out = model.get_feature_maps(x)
    print(f"Conv1 output: {conv1_out.shape}")
    print(f"Attn1 output: {attn1_out.shape}")
    print(f"Conv2 output: {conv2_out.shape}")
    print(f"Attn2 output: {attn2_out.shape}")
    
    # Test attention weights extraction
    print("\n--- Attention Weights Test ---")
    attn1_w, attn2_w = model.get_attention_weights(x)
    print(f"Attention weights 1: {attn1_w.shape}, range [{attn1_w.min():.3f}, {attn1_w.max():.3f}]")
    print(f"Attention weights 2: {attn2_w.shape}, range [{attn2_w.min():.3f}, {attn2_w.max():.3f}]")
    
    # Compare with CCNN
    compare_models(num_channels, num_features, num_classes)
    
    # GPU test
    print("\n--- GPU Test ---")
    if torch.cuda.is_available():
        model_gpu = model.cuda()
        x_gpu = x.cuda()
        with torch.no_grad():
            out_gpu = model_gpu(x_gpu)
        print(f"GPU forward pass successful, output device: {out_gpu.device}")
    else:
        print("CUDA not available")
    
    print("\n=== All Tests Passed ===")
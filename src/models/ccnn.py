"""
Complex Spectrum CNN (CCNN) for SSVEP classification.

This is the baseline model, identical to atten-CCNN but WITHOUT SE blocks.
Used for fair comparison to isolate the effect of attention mechanism.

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
    Conv2: Spectral filtering, kernel [1 × 20], 32 filters, same padding
        ↓
    BatchNorm → ReLU → Dropout
        ↓
    Flatten → Dense(144) → ReLU → Dense(num_classes)
        ↓
    Output: (batch, num_classes)
"""

import torch
import torch.nn as nn
from typing import Tuple


class CCNN(nn.Module):
    """
    Complex Spectrum CNN for SSVEP classification (baseline without SE blocks).
    
    This model uses frequency-domain features (complex spectrum) as input
    and learns spatial and spectral patterns through two convolutional layers.
    """
    
    def __init__(
        self,
        num_channels: int,
        num_features: int,
        num_classes: int,
        num_filters: int = 32,
        conv2_kernel_width: int = 20,
        fc_hidden_units: int = 144,
        dropout_rate: float = 0.25
    ):
        """
        Initialize CCNN.
        
        Args:
            num_channels: Number of EEG channels (Nch)
            num_features: Number of frequency features (Nsp)
            num_classes: Number of SSVEP targets
            num_filters: Number of filters in each conv layer (default: 32)
            conv2_kernel_width: Kernel width for Conv2 (default: 20)
            fc_hidden_units: Hidden units in first dense layer (default: 144)
            dropout_rate: Dropout probability (default: 0.25)
        """
        super().__init__()
        
        self.num_channels = num_channels
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_filters = num_filters
        
        # ============ Conv Block 1: Spatial Filtering ============
        # Input: (batch, 1, Nch, Nsp)
        # Kernel: (Nch, 1) - spans all channels, extracts spatial features
        # Padding: valid
        # Output: (batch, num_filters, 1, Nsp)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=num_filters,
            kernel_size=(num_channels, 1),
            padding=0  # valid
        )
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # ============ Conv Block 2: Spectral Filtering ============
        # Input: (batch, num_filters, 1, Nsp)
        # Kernel: (1, 20) - extracts spectral patterns
        # Padding: same - preserves feature dimension
        # Output: (batch, num_filters, 1, Nsp)
        self.conv2 = nn.Conv2d(
            in_channels=num_filters,
            out_channels=num_filters,
            kernel_size=(1, conv2_kernel_width),
            padding='same'  # PyTorch >= 1.9 supports 'same' directly
        )
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # ============ Classifier ============
        # Flatten: (batch, num_filters, 1, Nsp) → (batch, num_filters * Nsp)
        flatten_size = num_filters * num_features
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(flatten_size, fc_hidden_units)
        self.relu_fc = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(fc_hidden_units, num_classes)
        
        # Store for model summary
        self.flatten_size = flatten_size
        self.fc_hidden_units = fc_hidden_units
        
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
        
        # Conv Block 1: Spatial filtering
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        # Conv Block 2: Spectral filtering
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        # Classifier
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.fc_out(x)
        
        return x
    
    def get_feature_maps(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract intermediate feature maps for visualization.
        
        Args:
            x: Input tensor of shape (batch, num_channels, num_features)
            
        Returns:
            conv1_out: Features after Conv Block 1 (before dropout)
            conv2_out: Features after Conv Block 2 (before dropout)
            fc1_out: Features after first dense layer
        """
        x = x.unsqueeze(1)
        
        # Conv Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        conv1_out = x.clone()
        x = self.dropout1(x)
        
        # Conv Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        conv2_out = x.clone()
        x = self.dropout2(x)
        
        # FC1
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu_fc(x)
        fc1_out = x.clone()
        
        return conv1_out, conv2_out, fc1_out


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: CCNN):
    """Print model architecture summary."""
    print("=" * 65)
    print("CCNN Model Summary (Baseline without SE Blocks)")
    print("=" * 65)
    print(f"Input:  (batch, {model.num_channels}, {model.num_features})")
    print(f"Output: (batch, {model.num_classes})")
    print("-" * 65)
    print(f"Conv1:   kernel=({model.num_channels}, 1), filters={model.num_filters}, padding=valid")
    print(f"         → (batch, {model.num_filters}, 1, {model.num_features})")
    print(f"Conv2:   kernel=(1, 20), filters={model.num_filters}, padding=same")
    print(f"         → (batch, {model.num_filters}, 1, {model.num_features})")
    print(f"Flatten: → (batch, {model.flatten_size})")
    print(f"FC1:     → (batch, {model.fc_hidden_units})")
    print(f"FC_out:  → (batch, {model.num_classes})")
    print("-" * 65)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print("=" * 65)


if __name__ == "__main__":
    print("=== CCNN Model Test ===\n")
    
    # Configuration matching paper (3-channel, 12-class)
    num_channels = 3
    num_features = 594  # Complex spectrum: 297 freq bins × 2
    num_classes = 12
    
    # Create model
    model = CCNN(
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
    conv1_out, conv2_out, fc1_out = model.get_feature_maps(x)
    print(f"Conv1 output: {conv1_out.shape}")
    print(f"Conv2 output: {conv2_out.shape}")
    print(f"FC1 output:   {fc1_out.shape}")
    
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
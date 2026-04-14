"""
Neural Network Models for Federated Learning
Supports CNN and ResNet architectures for different datasets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional


class SimpleCNN(nn.Module):
    """
    Simple CNN for MNIST and Fashion-MNIST (28x28 grayscale images)

    Architecture:
        - Conv1: 32 filters, 3x3 kernel
        - Conv2: 64 filters, 3x3 kernel
        - FC1: 512 units
        - FC2: num_classes units
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 1,
        conv_channels: list = None,
        fc_hidden: int = 512,
        dropout: float = 0.5,
        input_size: int = 28
    ):
        """
        Initialize SimpleCNN

        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
            conv_channels: List of channel sizes for conv layers
            fc_hidden: Hidden units in FC layer
            dropout: Dropout rate
            input_size: Input image size (28 for MNIST, 32 for CIFAR-10)
        """
        super(SimpleCNN, self).__init__()

        if conv_channels is None:
            conv_channels = [32, 64]

        self.conv1 = nn.Conv2d(input_channels, conv_channels[0], kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(conv_channels[0], conv_channels[1], kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Calculate flattened size after conv layers
        # After 2 max pools (2x2): input_size / 4
        # For 28x28 input: after 2 max pools -> 7x7
        # For 32x32 input: after 2 max pools -> 8x8
        feature_size = input_size // 4
        fc_input_size = feature_size * feature_size * conv_channels[1]

        self.fc1 = nn.Linear(fc_input_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)

        self.conv_channels = conv_channels

    def forward(self, x):
        """Forward pass"""
        # Convolutional layers
        x = self.pool(F.relu(self.conv1(x)))  # Conv1 + ReLU + Pool
        x = self.pool(F.relu(self.conv2(x)))  # Conv2 + ReLU + Pool

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.fc2(x)

        return x


class CIFAR10_CNN(nn.Module):
    """
    CNN optimized for CIFAR-10 (32x32 RGB images)

    Architecture:
        - Conv1: 64 filters, 3x3
        - Conv2: 128 filters, 3x3
        - Conv3: 256 filters, 3x3
        - FC1: 512 units
        - FC2: num_classes units
    """

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.5
    ):
        """
        Initialize CIFAR10_CNN

        Args:
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super(CIFAR10_CNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)

        # Fully connected layers
        # After 3 max pools: 32 -> 16 -> 8 -> 4
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        """Forward pass"""
        # Block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # Block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class ResNet(nn.Module):
    """
    ResNet wrapper for federated learning

    Supports ResNet18, ResNet34, ResNet50
    Can be used with or without pretrained weights
    """

    def __init__(
        self,
        num_classes: int = 10,
        depth: int = 18,
        pretrained: bool = False,
        input_channels: int = 3
    ):
        """
        Initialize ResNet

        Args:
            num_classes: Number of output classes
            depth: ResNet depth (18, 34, or 50)
            pretrained: Use pretrained weights from ImageNet
            input_channels: Number of input channels
        """
        super(ResNet, self).__init__()

        # Select ResNet architecture
        if depth == 18:
            self.model = models.resnet18(pretrained=pretrained)
        elif depth == 34:
            self.model = models.resnet34(pretrained=pretrained)
        elif depth == 50:
            self.model = models.resnet50(pretrained=pretrained)
        else:
            raise ValueError(f"ResNet depth must be 18, 34, or 50, got {depth}")

        # Modify first conv layer if input channels != 3
        if input_channels != 3:
            self.model.conv1 = nn.Conv2d(
                input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        # Modify final FC layer for num_classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        """Forward pass"""
        return self.model(x)


def create_model(
    model_name: str,
    num_classes: int = 10,
    input_channels: int = 1,
    **kwargs
) -> nn.Module:
    """
    Factory function to create models

    Args:
        model_name: Name of model ("CNN" or "ResNet")
        num_classes: Number of output classes
        input_channels: Number of input channels
        **kwargs: Additional model-specific arguments

    Returns:
        PyTorch model
    """
    model_name = model_name.upper()

    if model_name == "CNN":
        # Choose appropriate CNN based on input channels
        if input_channels == 3:
            # CIFAR-10
            model = CIFAR10_CNN(
                num_classes=num_classes,
                dropout=kwargs.get('dropout', 0.5)
            )
        else:
            # MNIST or Fashion-MNIST
            model = SimpleCNN(
                num_classes=num_classes,
                input_channels=input_channels,
                conv_channels=kwargs.get('conv_channels', [32, 64]),
                fc_hidden=kwargs.get('fc_hidden', 512),
                dropout=kwargs.get('dropout', 0.5),
                input_size=kwargs.get('input_size', 28)
            )

    elif model_name == "RESNET":
        model = ResNet(
            num_classes=num_classes,
            depth=kwargs.get('depth', 18),
            pretrained=kwargs.get('pretrained', False),
            input_channels=input_channels
        )

    else:
        raise ValueError(f"Unknown model: {model_name}. Choose 'CNN' or 'ResNet'")

    return model


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in a model

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """
    Calculate model size in MB

    Args:
        model: PyTorch model

    Returns:
        Model size in megabytes
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.numel() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.numel() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Model Architecture Test")
    print("=" * 60)

    # Test SimpleCNN for MNIST
    print("\n[SimpleCNN for MNIST]")
    model_mnist = create_model("CNN", num_classes=10, input_channels=1)
    print(f"  Parameters: {count_parameters(model_mnist):,}")
    print(f"  Size: {get_model_size_mb(model_mnist):.2f} MB")

    # Test input
    x_mnist = torch.randn(4, 1, 28, 28)
    out_mnist = model_mnist(x_mnist)
    print(f"  Input shape: {x_mnist.shape}")
    print(f"  Output shape: {out_mnist.shape}")

    # Test CNN for CIFAR-10
    print("\n[CIFAR10_CNN]")
    model_cifar = create_model("CNN", num_classes=10, input_channels=3)
    print(f"  Parameters: {count_parameters(model_cifar):,}")
    print(f"  Size: {get_model_size_mb(model_cifar):.2f} MB")

    # Test input
    x_cifar = torch.randn(4, 3, 32, 32)
    out_cifar = model_cifar(x_cifar)
    print(f"  Input shape: {x_cifar.shape}")
    print(f"  Output shape: {out_cifar.shape}")

    # Test ResNet18
    print("\n[ResNet18]")
    model_resnet = create_model("ResNet", num_classes=10, input_channels=3, depth=18)
    print(f"  Parameters: {count_parameters(model_resnet):,}")
    print(f"  Size: {get_model_size_mb(model_resnet):.2f} MB")

    # Test input
    out_resnet = model_resnet(x_cifar)
    print(f"  Input shape: {x_cifar.shape}")
    print(f"  Output shape: {out_resnet.shape}")

    print("\n" + "=" * 60)

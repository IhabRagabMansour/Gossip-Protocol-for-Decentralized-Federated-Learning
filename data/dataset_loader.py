"""
Dataset Loader for Federated Learning
Supports MNIST, Fashion-MNIST, and CIFAR-10 datasets
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset
from typing import Tuple, Optional
import os


class DatasetLoader:
    """
    Handles loading and preprocessing of datasets for federated learning

    Supported datasets:
        - MNIST: 28x28 grayscale handwritten digits
        - F-MNIST (Fashion-MNIST): 28x28 grayscale fashion items
        - CIFAR-10: 32x32 RGB images of 10 object classes
    """

    def __init__(self, dataset_name: str, data_path: str = "./data/datasets"):
        """
        Initialize dataset loader

        Args:
            dataset_name: Name of dataset ("MNIST", "F-MNIST", or "CIFAR-10")
            data_path: Path to store/load datasets
        """
        self.dataset_name = dataset_name.upper()
        self.data_path = data_path

        # Validate dataset name
        valid_datasets = ["MNIST", "F-MNIST", "CIFAR-10"]
        if self.dataset_name not in valid_datasets:
            raise ValueError(f"Dataset must be one of {valid_datasets}, got {dataset_name}")

        # Create data directory if it doesn't exist
        os.makedirs(self.data_path, exist_ok=True)

        # Dataset properties
        self.num_classes = 10  # All supported datasets have 10 classes
        self.input_channels = 1 if self.dataset_name in ["MNIST", "F-MNIST"] else 3
        self.input_size = 28 if self.dataset_name in ["MNIST", "F-MNIST"] else 32

    def get_transforms(self, train: bool = True) -> transforms.Compose:
        """
        Get data transforms for preprocessing

        Args:
            train: Whether transforms are for training (enables augmentation)

        Returns:
            Composed transforms
        """
        if self.dataset_name in ["MNIST", "F-MNIST"]:
            # Grayscale image transforms
            transform_list = [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
            ]
        else:  # CIFAR-10
            if train:
                # Training with data augmentation
                transform_list = [
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465),
                                       (0.2023, 0.1994, 0.2010))
                ]
            else:
                # Testing without augmentation
                transform_list = [
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465),
                                       (0.2023, 0.1994, 0.2010))
                ]

        return transforms.Compose(transform_list)

    def load_dataset(self, train: bool = True, download: bool = True) -> Dataset:
        """
        Load the specified dataset

        Args:
            train: Load training set (True) or test set (False)
            download: Download dataset if not available

        Returns:
            PyTorch Dataset object
        """
        transform = self.get_transforms(train=train)

        if self.dataset_name == "MNIST":
            dataset = datasets.MNIST(
                root=self.data_path,
                train=train,
                download=download,
                transform=transform
            )
        elif self.dataset_name == "F-MNIST":
            dataset = datasets.FashionMNIST(
                root=self.data_path,
                train=train,
                download=download,
                transform=transform
            )
        elif self.dataset_name == "CIFAR-10":
            dataset = datasets.CIFAR10(
                root=self.data_path,
                train=train,
                download=download,
                transform=transform
            )

        return dataset

    def load_data(
        self,
        download: bool = True
    ) -> Tuple[Dataset, Dataset]:
        """
        Load both training and test datasets

        Args:
            download: Download datasets if not available

        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        train_dataset = self.load_dataset(train=True, download=download)
        test_dataset = self.load_dataset(train=False, download=download)

        return train_dataset, test_dataset

    def get_data_loaders(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        batch_size: int = 64,
        shuffle_train: bool = True,
        num_workers: int = 2
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create data loaders from datasets

        Args:
            train_dataset: Training dataset
            test_dataset: Test dataset
            batch_size: Batch size for loading
            shuffle_train: Shuffle training data
            num_workers: Number of worker processes for data loading

        Returns:
            Tuple of (train_loader, test_loader)
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        return train_loader, test_loader

    def get_dataset_info(self) -> dict:
        """
        Get information about the dataset

        Returns:
            Dictionary containing dataset properties
        """
        return {
            "name": self.dataset_name,
            "num_classes": self.num_classes,
            "input_channels": self.input_channels,
            "input_size": self.input_size,
            "train_samples": 60000 if self.dataset_name in ["MNIST", "F-MNIST"] else 50000,
            "test_samples": 10000,
        }


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Dataset Loader Test")
    print("=" * 60)

    # Test each dataset
    for dataset_name in ["MNIST", "F-MNIST", "CIFAR-10"]:
        print(f"\n[{dataset_name}]")

        loader = DatasetLoader(dataset_name)
        info = loader.get_dataset_info()

        print(f"  Classes: {info['num_classes']}")
        print(f"  Input size: {info['input_size']}x{info['input_size']}")
        print(f"  Channels: {info['input_channels']}")
        print(f"  Train samples: {info['train_samples']}")
        print(f"  Test samples: {info['test_samples']}")

        # Load datasets
        train_data, test_data = loader.load_data()
        print(f"  ✓ Loaded successfully")

        # Create data loaders
        train_loader, test_loader = loader.get_data_loaders(
            train_data, test_data, batch_size=64
        )
        print(f"  ✓ Data loaders created")

        # Get a batch
        images, labels = next(iter(train_loader))
        print(f"  Batch shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")

    print("\n" + "=" * 60)

"""
Data Utilities for Federated Learning
Handles data partitioning for IID and Non-IID scenarios
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from typing import List, Tuple, Dict
from collections import defaultdict


class DataPartitioner:
    """
    Partitions datasets for federated learning clients

    Supports:
        - IID: Independent and Identically Distributed data
        - Non-IID: Non-uniform data distribution across clients
    """

    def __init__(self, dataset: Dataset, num_clients: int, seed: int = 42):
        """
        Initialize data partitioner

        Args:
            dataset: PyTorch dataset to partition
            num_clients: Number of clients to split data among
            seed: Random seed for reproducibility
        """
        self.dataset = dataset
        self.num_clients = num_clients
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # Get labels from dataset
        self.labels = self._extract_labels()
        self.num_classes = len(np.unique(self.labels))

    def _extract_labels(self) -> np.ndarray:
        """Extract labels from dataset"""
        if hasattr(self.dataset, 'targets'):
            # For torchvision datasets
            if isinstance(self.dataset.targets, torch.Tensor):
                return self.dataset.targets.numpy()
            else:
                return np.array(self.dataset.targets)
        elif hasattr(self.dataset, 'labels'):
            return np.array(self.dataset.labels)
        else:
            # Fallback: iterate through dataset
            labels = []
            for _, label in self.dataset:
                labels.append(label)
            return np.array(labels)

    def partition_iid(self) -> List[List[int]]:
        """
        Partition data in IID manner (uniform random split)

        Each client receives approximately equal amount of data
        with similar class distribution

        Returns:
            List of client indices, where each element is a list of sample indices
        """
        num_samples = len(self.dataset)
        indices = np.arange(num_samples)

        # Shuffle indices
        self.rng.shuffle(indices)

        # Split into equal parts
        client_indices = np.array_split(indices, self.num_clients)

        # Convert to list of lists
        return [indices.tolist() for indices in client_indices]

    def partition_non_iid_class_based(
        self,
        classes_per_client: int = 2
    ) -> List[List[int]]:
        """
        Partition data in Non-IID manner based on classes

        Each client receives data from only a subset of classes

        Args:
            classes_per_client: Number of classes each client should have

        Returns:
            List of client indices
        """
        if classes_per_client > self.num_classes:
            raise ValueError(
                f"classes_per_client ({classes_per_client}) cannot exceed "
                f"total classes ({self.num_classes})"
            )

        # Group indices by class
        class_indices = defaultdict(list)
        for idx, label in enumerate(self.labels):
            class_indices[label].append(idx)

        # Shuffle indices within each class
        for label in class_indices:
            self.rng.shuffle(class_indices[label])

        # Assign classes to clients
        client_indices = [[] for _ in range(self.num_clients)]

        # Create class assignments (each client gets specific classes)
        all_classes = list(range(self.num_classes))

        # Calculate how many times each class needs to be distributed
        total_assignments = self.num_clients * classes_per_client
        times_to_repeat = total_assignments // self.num_classes

        # Create expanded class list
        expanded_classes = all_classes * times_to_repeat
        remaining = total_assignments - len(expanded_classes)
        if remaining > 0:
            expanded_classes.extend(self.rng.choice(all_classes, remaining, replace=False).tolist())

        # Shuffle and assign
        self.rng.shuffle(expanded_classes)
        class_assignments = [
            expanded_classes[i * classes_per_client:(i + 1) * classes_per_client]
            for i in range(self.num_clients)
        ]

        # Distribute samples of assigned classes to clients
        for client_id, assigned_classes in enumerate(class_assignments):
            for class_label in assigned_classes:
                # Get samples for this class
                samples = class_indices[class_label]

                # Calculate how many samples this client should get
                # Divide equally among clients who have this class
                clients_with_class = sum(
                    1 for assignment in class_assignments if class_label in assignment
                )
                samples_per_client = len(samples) // clients_with_class

                # Take samples for this client
                start_idx = 0
                for cid, assignment in enumerate(class_assignments):
                    if class_label in assignment:
                        if cid == client_id:
                            client_indices[client_id].extend(
                                samples[start_idx:start_idx + samples_per_client]
                            )
                            break
                        start_idx += samples_per_client

        # Shuffle each client's indices
        for indices in client_indices:
            self.rng.shuffle(indices)

        return client_indices

    def partition_non_iid_dirichlet(
        self,
        alpha: float = 0.5,
        min_samples: int = 10
    ) -> List[List[int]]:
        """
        Partition data using Dirichlet distribution (most realistic Non-IID)

        Uses Dirichlet distribution to create heterogeneous data splits
        Lower alpha = more heterogeneous (more Non-IID)
        Higher alpha = more homogeneous (closer to IID)

        Args:
            alpha: Concentration parameter (lower = more heterogeneous)
            min_samples: Minimum samples per client

        Returns:
            List of client indices
        """
        # Group indices by class
        class_indices = defaultdict(list)
        for idx, label in enumerate(self.labels):
            class_indices[label].append(idx)

        client_indices = [[] for _ in range(self.num_clients)]

        # For each class, distribute samples according to Dirichlet
        for class_label, indices in class_indices.items():
            self.rng.shuffle(indices)

            # Sample proportions from Dirichlet distribution
            proportions = self.rng.dirichlet(
                np.repeat(alpha, self.num_clients)
            )

            # Convert proportions to sample counts
            proportions = np.array([
                p * (len(indices) < min_samples * self.num_clients)
                + (1.0 / self.num_clients) * (len(indices) >= min_samples * self.num_clients)
                for p in proportions
            ])
            proportions = proportions / proportions.sum()
            counts = (proportions * len(indices)).astype(int)

            # Adjust for rounding errors
            counts[-1] = len(indices) - counts[:-1].sum()

            # Distribute samples to clients
            start_idx = 0
            for client_id, count in enumerate(counts):
                end_idx = start_idx + count
                client_indices[client_id].extend(indices[start_idx:end_idx])
                start_idx = end_idx

        # Shuffle each client's indices and ensure minimum samples
        for i, indices in enumerate(client_indices):
            self.rng.shuffle(indices)
            if len(indices) < min_samples:
                print(f"Warning: Client {i} has only {len(indices)} samples (< {min_samples})")

        return client_indices

    def create_client_datasets(
        self,
        partition_method: str = "iid",
        **kwargs
    ) -> List[Subset]:
        """
        Create client datasets based on partition method

        Args:
            partition_method: "iid", "class_based", or "dirichlet"
            **kwargs: Additional arguments for partition methods

        Returns:
            List of Subset datasets, one per client
        """
        if partition_method == "iid":
            client_indices = self.partition_iid()
        elif partition_method == "class_based":
            classes_per_client = kwargs.get("classes_per_client", 2)
            client_indices = self.partition_non_iid_class_based(classes_per_client)
        elif partition_method == "dirichlet":
            alpha = kwargs.get("alpha", 0.5)
            min_samples = kwargs.get("min_samples", 10)
            client_indices = self.partition_non_iid_dirichlet(alpha, min_samples)
        else:
            raise ValueError(
                f"Unknown partition method: {partition_method}. "
                f"Choose from: 'iid', 'class_based', 'dirichlet'"
            )

        # Create Subset datasets for each client
        client_datasets = [
            Subset(self.dataset, indices) for indices in client_indices
        ]

        return client_datasets, client_indices

    def get_partition_stats(self, client_indices: List[List[int]]) -> Dict:
        """
        Calculate statistics about data partition

        Args:
            client_indices: List of indices for each client

        Returns:
            Dictionary with partition statistics
        """
        stats = {
            "num_clients": self.num_clients,
            "total_samples": len(self.dataset),
            "client_samples": [len(indices) for indices in client_indices],
            "client_class_distribution": []
        }

        # Calculate class distribution for each client
        for indices in client_indices:
            client_labels = self.labels[indices]
            class_counts = np.bincount(client_labels, minlength=self.num_classes)
            stats["client_class_distribution"].append(class_counts.tolist())

        # Calculate mean and std of samples per client
        stats["mean_samples_per_client"] = np.mean(stats["client_samples"])
        stats["std_samples_per_client"] = np.std(stats["client_samples"])

        return stats


def print_partition_stats(stats: Dict):
    """
    Pretty print partition statistics

    Args:
        stats: Statistics dictionary from get_partition_stats
    """
    print("=" * 60)
    print("Data Partition Statistics")
    print("=" * 60)
    print(f"Total clients: {stats['num_clients']}")
    print(f"Total samples: {stats['total_samples']}")
    print(f"Mean samples per client: {stats['mean_samples_per_client']:.1f}")
    print(f"Std samples per client: {stats['std_samples_per_client']:.1f}")
    print(f"\nSamples per client: {stats['client_samples']}")

    print(f"\nClass distribution per client:")
    for i, dist in enumerate(stats['client_class_distribution']):
        print(f"  Client {i:2d}: {dist}")

    print("=" * 60)


# Example usage and testing
if __name__ == "__main__":
    from dataset_loader import DatasetLoader

    print("=" * 60)
    print("Data Partitioner Test")
    print("=" * 60)

    # Load MNIST dataset
    loader = DatasetLoader("MNIST")
    train_dataset, _ = loader.load_data()

    # Create partitioner
    partitioner = DataPartitioner(train_dataset, num_clients=5, seed=42)

    # Test IID partition
    print("\n[IID Partition]")
    client_datasets_iid, client_indices_iid = partitioner.create_client_datasets("iid")
    stats_iid = partitioner.get_partition_stats(client_indices_iid)
    print_partition_stats(stats_iid)

    # Test Class-based Non-IID
    print("\n[Non-IID Class-Based Partition]")
    client_datasets_class, client_indices_class = partitioner.create_client_datasets(
        "class_based", classes_per_client=2
    )
    stats_class = partitioner.get_partition_stats(client_indices_class)
    print_partition_stats(stats_class)

    # Test Dirichlet Non-IID
    print("\n[Non-IID Dirichlet Partition]")
    client_datasets_dir, client_indices_dir = partitioner.create_client_datasets(
        "dirichlet", alpha=0.5
    )
    stats_dir = partitioner.get_partition_stats(client_indices_dir)
    print_partition_stats(stats_dir)

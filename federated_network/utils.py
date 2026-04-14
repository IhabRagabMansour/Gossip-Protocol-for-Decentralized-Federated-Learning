"""
Utility Functions for Federated Network
Helper functions for client selection, communication simulation, etc.
"""

import random
import numpy as np
from typing import List, Dict
import torch


def select_clients(
    total_clients: int,
    clients_per_round: int,
    strategy: str = "random",
    seed: int = None
) -> List[int]:
    """
    Select clients for a training round

    Args:
        total_clients: Total number of available clients
        clients_per_round: Number of clients to select
        strategy: Selection strategy ("random" or "all")
        seed: Random seed for reproducibility

    Returns:
        List of selected client IDs
    """
    if strategy == "all":
        return list(range(total_clients))

    if seed is not None:
        random.seed(seed)

    if clients_per_round >= total_clients:
        return list(range(total_clients))

    return random.sample(range(total_clients), clients_per_round)


def calculate_model_difference(
    weights1: Dict[str, torch.Tensor],
    weights2: Dict[str, torch.Tensor]
) -> float:
    """
    Calculate L2 distance between two model weight dictionaries

    Args:
        weights1: First model weights
        weights2: Second model weights

    Returns:
        L2 distance between weights
    """
    distance = 0.0

    for key in weights1.keys():
        if key in weights2:
            diff = weights1[key] - weights2[key]
            distance += torch.sum(diff ** 2).item()

    return np.sqrt(distance)


def simulate_communication_delay(
    min_delay: float = 0.0,
    max_delay: float = 1.0
) -> float:
    """
    Simulate communication delay between client and server

    Args:
        min_delay: Minimum delay in seconds
        max_delay: Maximum delay in seconds

    Returns:
        Random delay value
    """
    return random.uniform(min_delay, max_delay)


def simulate_client_dropout(
    client_ids: List[int],
    dropout_rate: float = 0.1,
    seed: int = None
) -> List[int]:
    """
    Simulate client dropout (clients failing to respond)

    Args:
        client_ids: List of client IDs
        dropout_rate: Probability of each client dropping out
        seed: Random seed

    Returns:
        List of client IDs that successfully responded
    """
    if seed is not None:
        random.seed(seed)

    active_clients = []
    for client_id in client_ids:
        if random.random() > dropout_rate:
            active_clients.append(client_id)

    return active_clients


def compress_weights(
    weights: Dict[str, torch.Tensor],
    compression_ratio: float = 0.5
) -> Dict[str, torch.Tensor]:
    """
    Simulate weight compression for communication efficiency

    Args:
        weights: Model weights
        compression_ratio: Ratio of weights to keep (0.5 = 50% sparsity)

    Returns:
        Compressed weights
    """
    compressed = {}

    for key, tensor in weights.items():
        # Create a copy
        compressed_tensor = tensor.clone()

        # Apply top-k sparsification
        k = int(tensor.numel() * compression_ratio)

        if k > 0:
            flat_tensor = compressed_tensor.view(-1)
            threshold = torch.topk(torch.abs(flat_tensor), k)[0][-1]
            mask = torch.abs(compressed_tensor) >= threshold
            compressed_tensor = compressed_tensor * mask

        compressed[key] = compressed_tensor

    return compressed


def get_client_resources(
    client_id: int,
    heterogeneous: bool = True
) -> Dict[str, float]:
    """
    Get simulated resource constraints for a client

    Args:
        client_id: Client ID
        heterogeneous: Whether to simulate heterogeneous resources

    Returns:
        Dictionary with resource specifications
    """
    if not heterogeneous:
        return {
            "compute_speed": 1.0,
            "bandwidth": 1.0,
            "battery": 1.0
        }

    # Use client_id as seed for consistent resources
    random.seed(client_id)

    return {
        "compute_speed": random.uniform(0.5, 1.5),  # Relative compute speed
        "bandwidth": random.uniform(0.3, 1.0),      # Relative bandwidth
        "battery": random.uniform(0.6, 1.0)         # Battery level
    }


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Federated Network Utils Test")
    print("=" * 60)

    # Test client selection
    print("\n[Client Selection]")
    selected = select_clients(10, 5, strategy="random", seed=42)
    print(f"  Selected clients: {selected}")

    # Test model difference
    print("\n[Model Difference]")
    weights1 = {"layer1": torch.randn(10, 5), "layer2": torch.randn(5, 2)}
    weights2 = {"layer1": torch.randn(10, 5), "layer2": torch.randn(5, 2)}
    diff = calculate_model_difference(weights1, weights2)
    print(f"  L2 distance: {diff:.4f}")

    # Test client dropout
    print("\n[Client Dropout]")
    all_clients = list(range(10))
    active = simulate_client_dropout(all_clients, dropout_rate=0.3, seed=42)
    print(f"  Active clients: {active}")
    print(f"  Dropout: {len(all_clients) - len(active)} clients")

    # Test compression
    print("\n[Weight Compression]")
    original_weights = {"layer": torch.randn(100)}
    compressed = compress_weights(original_weights, compression_ratio=0.5)
    sparsity = (compressed["layer"] == 0).sum().item() / compressed["layer"].numel()
    print(f"  Sparsity: {sparsity * 100:.1f}%")

    # Test resource simulation
    print("\n[Client Resources]")
    for i in range(3):
        resources = get_client_resources(i, heterogeneous=True)
        print(f"  Client {i}: {resources}")

    print("\n" + "=" * 60)

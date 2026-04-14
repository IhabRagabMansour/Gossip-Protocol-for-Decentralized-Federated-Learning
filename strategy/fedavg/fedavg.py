"""
Federated Averaging (FedAvg) Strategy

Implementation of the FedAvg algorithm from:
"Communication-Efficient Learning of Deep Networks from Decentralized Data"
by McMahan et al., 2017

FedAvg aggregates client model updates by computing a weighted average
based on the number of training samples at each client.
"""

import torch
from typing import List, Dict
from collections import OrderedDict
import copy


def federated_averaging(
    client_updates: List[Dict],
    weighted: bool = True
) -> OrderedDict:
    """
    Federated Averaging (FedAvg) algorithm

    Aggregates client model weights using weighted or simple averaging.

    Args:
        client_updates: List of dictionaries containing:
            - "weights": Client model state dict
            - "num_samples": Number of training samples
            - "metrics": Training metrics (optional)
        weighted: If True, weight by number of samples (recommended)
                 If False, simple average (all clients equal weight)

    Returns:
        Aggregated model weights (state dict)

    Algorithm:
        If weighted:
            w_global = Σ(n_k / n_total) * w_k
        If unweighted:
            w_global = (1/K) * Σ w_k

        where:
            w_k = weights from client k
            n_k = number of samples at client k
            n_total = total samples across all clients
            K = number of clients
    """
    if not client_updates:
        raise ValueError("No client updates provided for aggregation")

    # Calculate total samples and number of clients
    total_samples = sum(update["num_samples"] for update in client_updates)
    num_clients = len(client_updates)

    # Initialize aggregated weights with zeros
    aggregated_weights = OrderedDict()
    first_weights = client_updates[0]["weights"]

    for key in first_weights.keys():
        # Check if this is a floating point tensor (trainable weights)
        # or integer tensor (buffers like batch norm stats)
        if first_weights[key].dtype in [torch.float32, torch.float64, torch.float16]:
            aggregated_weights[key] = torch.zeros_like(first_weights[key])
        else:
            # For integer/long tensors (like indices), just copy from first client
            aggregated_weights[key] = first_weights[key].clone()

    # Aggregate weights
    for update in client_updates:
        client_weights = update["weights"]
        num_samples = update["num_samples"]

        # Calculate weight for this client
        if weighted:
            # Weight by proportion of total samples
            weight = num_samples / total_samples
        else:
            # Equal weight for all clients
            weight = 1.0 / num_clients

        # Add weighted client contribution (only for float tensors)
        for key in aggregated_weights.keys():
            if aggregated_weights[key].dtype in [torch.float32, torch.float64, torch.float16]:
                aggregated_weights[key] += weight * client_weights[key]

    return aggregated_weights


def federated_averaging_gradients(
    client_gradients: List[Dict],
    weighted: bool = True
) -> OrderedDict:
    """
    FedAvg for gradient updates (alternative formulation)

    Instead of aggregating weights, aggregate gradients.
    Useful for some FL variants.

    Args:
        client_gradients: List of dictionaries containing:
            - "gradients": Client gradients
            - "num_samples": Number of training samples
        weighted: Weight by number of samples

    Returns:
        Aggregated gradients
    """
    if not client_gradients:
        raise ValueError("No client gradients provided for aggregation")

    total_samples = sum(update["num_samples"] for update in client_gradients)
    num_clients = len(client_gradients)

    # Initialize aggregated gradients
    aggregated_grads = OrderedDict()
    first_grads = client_gradients[0]["gradients"]

    for key in first_grads.keys():
        aggregated_grads[key] = torch.zeros_like(first_grads[key])

    # Aggregate gradients
    for update in client_gradients:
        grads = update["gradients"]
        num_samples = update["num_samples"]

        weight = num_samples / total_samples if weighted else 1.0 / num_clients

        for key in aggregated_grads.keys():
            aggregated_grads[key] += weight * grads[key]

    return aggregated_grads


def compute_weight_differences(
    client_weights: OrderedDict,
    global_weights: OrderedDict
) -> OrderedDict:
    """
    Compute difference between client and global weights

    Useful for some FL algorithms that need weight deltas

    Args:
        client_weights: Client model weights
        global_weights: Global model weights

    Returns:
        Weight differences (client - global)
    """
    differences = OrderedDict()

    for key in client_weights.keys():
        differences[key] = client_weights[key] - global_weights[key]

    return differences


def apply_weight_differences(
    global_weights: OrderedDict,
    weight_differences: OrderedDict,
    learning_rate: float = 1.0
) -> OrderedDict:
    """
    Apply weight differences to global model

    Args:
        global_weights: Current global model weights
        weight_differences: Aggregated weight differences
        learning_rate: Server learning rate (default 1.0)

    Returns:
        Updated global weights
    """
    updated_weights = OrderedDict()

    for key in global_weights.keys():
        updated_weights[key] = global_weights[key] + learning_rate * weight_differences[key]

    return updated_weights


class FedAvgAggregator:
    """
    Stateful FedAvg aggregator

    Useful for tracking aggregation statistics and history
    """

    def __init__(self, weighted: bool = True):
        """
        Initialize FedAvg aggregator

        Args:
            weighted: Use weighted averaging
        """
        self.weighted = weighted
        self.aggregation_history = []

    def aggregate(self, client_updates: List[Dict]) -> OrderedDict:
        """
        Aggregate client updates

        Args:
            client_updates: List of client update dictionaries

        Returns:
            Aggregated weights
        """
        aggregated_weights = federated_averaging(client_updates, self.weighted)

        # Track statistics
        stats = {
            "num_clients": len(client_updates),
            "total_samples": sum(u["num_samples"] for u in client_updates),
            "avg_loss": sum(
                u["metrics"]["loss"] * u["num_samples"] for u in client_updates
            ) / sum(u["num_samples"] for u in client_updates),
            "avg_accuracy": sum(
                u["metrics"]["accuracy"] * u["num_samples"] for u in client_updates
            ) / sum(u["num_samples"] for u in client_updates),
        }

        self.aggregation_history.append(stats)

        return aggregated_weights

    def get_statistics(self) -> List[Dict]:
        """Get aggregation statistics history"""
        return self.aggregation_history

    def reset_statistics(self):
        """Reset aggregation statistics"""
        self.aggregation_history = []


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("FedAvg Strategy Test")
    print("=" * 60)

    # Create dummy client updates
    num_clients = 3
    client_updates = []

    for i in range(num_clients):
        # Create dummy weights
        weights = OrderedDict({
            "layer1.weight": torch.randn(10, 5) + i,  # Different for each client
            "layer1.bias": torch.randn(10) + i,
            "layer2.weight": torch.randn(2, 10) + i,
            "layer2.bias": torch.randn(2) + i
        })

        client_updates.append({
            "client_id": i,
            "weights": weights,
            "num_samples": (i + 1) * 100,  # Different sample counts
            "metrics": {
                "loss": 0.5 - i * 0.1,
                "accuracy": 80.0 + i * 5.0
            }
        })

    print(f"\nClient Updates:")
    for update in client_updates:
        print(f"  Client {update['client_id']}: "
              f"{update['num_samples']} samples, "
              f"loss={update['metrics']['loss']:.2f}, "
              f"acc={update['metrics']['accuracy']:.1f}%")

    # Test weighted averaging
    print("\n[Weighted FedAvg]")
    aggregated_weighted = federated_averaging(client_updates, weighted=True)
    print(f"  Aggregated {len(aggregated_weighted)} parameter tensors")

    # Test unweighted averaging
    print("\n[Unweighted FedAvg]")
    aggregated_unweighted = federated_averaging(client_updates, weighted=False)
    print(f"  Aggregated {len(aggregated_unweighted)} parameter tensors")

    # Test stateful aggregator
    print("\n[Stateful Aggregator]")
    aggregator = FedAvgAggregator(weighted=True)

    for round_num in range(3):
        aggregated = aggregator.aggregate(client_updates)
        stats = aggregator.get_statistics()[-1]
        print(f"  Round {round_num + 1}: "
              f"loss={stats['avg_loss']:.4f}, "
              f"acc={stats['avg_accuracy']:.2f}%")

    print("\n" + "=" * 60)

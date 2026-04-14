"""
Aggregation Strategies for Gossip Protocol
Client-side model aggregation with peers
"""

from strategy.fedavg.fedavg import federated_averaging
from typing import List, Dict
from collections import OrderedDict


def gossip_averaging(peer_updates: List[Dict], weighted: bool = True) -> OrderedDict:
    """
    Aggregate models at client level in gossip protocol

    This is the same as FedAvg but applied at the client level:
    - In centralized FedAvg: Server aggregates N client models
    - In gossip: Each client aggregates K peer models (including own)

    Args:
        peer_updates: List of peer model updates
            Each dict contains:
                - "weights": Model state dict
                - "num_samples": Number of training samples
        weighted: Weight by number of samples

    Returns:
        Aggregated model weights
    """
    # Reuse FedAvg implementation
    # The math is the same: weighted average of models
    return federated_averaging(peer_updates, weighted=weighted)


def momentum_gossip(
    peer_updates: List[Dict],
    previous_model: OrderedDict,
    momentum: float = 0.9,
    weighted: bool = True
) -> OrderedDict:
    """
    Gossip aggregation with momentum

    Combines gossip averaging with momentum for faster convergence

    Args:
        peer_updates: List of peer model updates
        previous_model: Client's previous model (for momentum)
        momentum: Momentum coefficient (0.9 typical)
        weighted: Weight peer updates by samples

    Returns:
        Aggregated model with momentum
    """
    # Get standard gossip average
    aggregated = gossip_averaging(peer_updates, weighted=weighted)

    # Apply momentum (placeholder for future implementation)
    # For now, just return standard aggregation
    # TODO: Implement momentum: new = momentum * old + (1-momentum) * aggregated

    return aggregated


def adaptive_gossip(
    peer_updates: List[Dict],
    peer_performance: List[float],
    weighted: bool = True
) -> OrderedDict:
    """
    Adaptive gossip aggregation

    Weight peers not just by data size, but also by performance

    Args:
        peer_updates: List of peer model updates
        peer_performance: Performance metrics for each peer (e.g., accuracy)
        weighted: Base weighting on samples

    Returns:
        Aggregated model with adaptive weighting
    """
    # Placeholder for adaptive aggregation
    # For now, use standard gossip
    # TODO: Implement adaptive weighting based on performance

    return gossip_averaging(peer_updates, weighted=weighted)


# Map strategy names to functions
GOSSIP_STRATEGIES = {
    "FedAvg": gossip_averaging,
    "momentum": momentum_gossip,
    "adaptive": adaptive_gossip,
}


def get_gossip_aggregation(strategy_name: str):
    """
    Get aggregation function by name

    Args:
        strategy_name: Name of strategy

    Returns:
        Aggregation function
    """
    if strategy_name not in GOSSIP_STRATEGIES:
        raise ValueError(
            f"Unknown gossip strategy: {strategy_name}. "
            f"Available: {list(GOSSIP_STRATEGIES.keys())}"
        )

    return GOSSIP_STRATEGIES[strategy_name]


# Example usage
if __name__ == "__main__":
    import torch

    print("=" * 60)
    print("Gossip Aggregation Test")
    print("=" * 60)

    # Create dummy peer updates
    peer_updates = []
    for i in range(3):
        weights = OrderedDict({
            "layer1.weight": torch.randn(10, 5),
            "layer1.bias": torch.randn(10),
        })
        peer_updates.append({
            "weights": weights,
            "num_samples": (i + 1) * 100
        })

    # Test gossip averaging
    print("\nTesting gossip averaging...")
    aggregated = gossip_averaging(peer_updates, weighted=True)
    print(f"  Aggregated {len(aggregated)} layers")
    print("  ✓ Gossip averaging works")

    print("\n" + "=" * 60)

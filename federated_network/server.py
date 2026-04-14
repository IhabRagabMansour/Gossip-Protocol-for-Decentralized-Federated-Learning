"""
Federated Learning Server
Handles model distribution, aggregation, and global evaluation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Dict, Tuple, Optional
import copy


class Server:
    """
    Federated Learning Server

    The server:
        - Maintains the global model
        - Distributes model to clients
        - Aggregates client updates
        - Evaluates global model on test data
    """

    def __init__(
        self,
        global_model: nn.Module,
        test_loader: Optional[DataLoader] = None,
        device: str = "cpu"
    ):
        """
        Initialize federated learning server

        Args:
            global_model: Initial global model
            test_loader: DataLoader for test data (optional)
            device: Device to run on ("cpu", "cuda", or "mps")
        """
        self.global_model = global_model.to(device)
        self.test_loader = test_loader
        self.device = device

        # Track client updates
        self.client_updates = []

        # Training history
        self.history = {
            "rounds": [],
            "train_loss": [],
            "train_accuracy": [],
            "test_loss": [],
            "test_accuracy": []
        }

    def get_global_model(self) -> nn.Module:
        """
        Get reference to global model

        Returns:
            Global model
        """
        return self.global_model

    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        """
        Get global model weights for distribution to clients

        Returns:
            Deep copy of global model state dict
        """
        return copy.deepcopy(self.global_model.state_dict())

    def receive_update(
        self,
        client_id: int,
        weights: Dict[str, torch.Tensor],
        num_samples: int,
        metrics: Dict[str, float]
    ):
        """
        Receive update from a client

        Args:
            client_id: Client identifier
            weights: Updated model weights from client
            num_samples: Number of samples used for training
            metrics: Training metrics from client
        """
        self.client_updates.append({
            "client_id": client_id,
            "weights": weights,
            "num_samples": num_samples,
            "metrics": metrics
        })

    def aggregate_weights(
        self,
        aggregation_strategy: callable,
        **strategy_kwargs
    ):
        """
        Aggregate client updates using specified strategy

        Args:
            aggregation_strategy: Function that aggregates client weights
            **strategy_kwargs: Additional arguments for aggregation strategy
        """
        if not self.client_updates:
            raise ValueError("No client updates to aggregate")

        # Call aggregation strategy
        aggregated_weights = aggregation_strategy(
            self.client_updates,
            **strategy_kwargs
        )

        # Update global model
        self.global_model.load_state_dict(aggregated_weights)

        # Clear client updates for next round
        self.client_updates = []

    def evaluate(
        self,
        data_loader: Optional[DataLoader] = None,
        verbose: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate global model on test data

        Args:
            data_loader: DataLoader to use (defaults to self.test_loader)
            verbose: Print evaluation results

        Returns:
            Dictionary with evaluation metrics
        """
        if data_loader is None:
            data_loader = self.test_loader

        if data_loader is None:
            raise ValueError("No test data available for evaluation")

        self.global_model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.global_model(data)
                loss = criterion(output, target)

                total_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                total_correct += pred.eq(target.view_as(pred)).sum().item()
                total_samples += data.size(0)

        avg_loss = total_loss / total_samples
        accuracy = 100.0 * total_correct / total_samples

        if verbose:
            print(
                f"Server | "
                f"Test Loss: {avg_loss:.4f} | "
                f"Test Accuracy: {accuracy:.2f}%"
            )

        return {
            "loss": avg_loss,
            "accuracy": accuracy
        }

    def get_client_metrics(self) -> Dict[str, float]:
        """
        Get aggregated metrics from current round's client updates

        Returns:
            Dictionary with average client metrics
        """
        if not self.client_updates:
            return {"loss": 0.0, "accuracy": 0.0}

        total_samples = sum(update["num_samples"] for update in self.client_updates)

        # Weighted average of client metrics
        avg_loss = sum(
            update["metrics"]["loss"] * update["num_samples"]
            for update in self.client_updates
        ) / total_samples

        avg_accuracy = sum(
            update["metrics"]["accuracy"] * update["num_samples"]
            for update in self.client_updates
        ) / total_samples

        return {
            "loss": avg_loss,
            "accuracy": avg_accuracy
        }

    def update_history(
        self,
        round_num: int,
        train_metrics: Dict[str, float],
        test_metrics: Dict[str, float]
    ):
        """
        Update training history

        Args:
            round_num: Current round number
            train_metrics: Training metrics from clients
            test_metrics: Test metrics from server evaluation
        """
        self.history["rounds"].append(round_num)
        self.history["train_loss"].append(train_metrics["loss"])
        self.history["train_accuracy"].append(train_metrics["accuracy"])
        self.history["test_loss"].append(test_metrics["loss"])
        self.history["test_accuracy"].append(test_metrics["accuracy"])

    def get_history(self) -> Dict[str, List]:
        """
        Get training history

        Returns:
            Dictionary with training history
        """
        return self.history

    def save_model(self, path: str):
        """
        Save global model to disk

        Args:
            path: Path to save model
        """
        torch.save({
            "model_state_dict": self.global_model.state_dict(),
            "history": self.history
        }, path)
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        """
        Load global model from disk

        Args:
            path: Path to load model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.global_model.load_state_dict(checkpoint["model_state_dict"])
        self.history = checkpoint.get("history", self.history)
        print(f"Model loaded from {path}")

    def __repr__(self) -> str:
        """String representation"""
        return f"Server(device={self.device}, pending_updates={len(self.client_updates)})"


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Server Test")
    print("=" * 60)

    # Create a simple model
    from models.model import create_model

    model = create_model("CNN", num_classes=10, input_channels=1)

    # Create server
    server = Server(
        global_model=model,
        device="cpu"
    )

    print(f"\n{server}")

    # Simulate client updates
    print("\nSimulating client updates...")

    for i in range(3):
        # Get global weights
        global_weights = server.get_global_weights()

        # Simulate client training (just return same weights with dummy metrics)
        client_weights = global_weights
        num_samples = 1000 + i * 100

        metrics = {
            "loss": 0.5 - i * 0.1,
            "accuracy": 80.0 + i * 2.0
        }

        # Send update to server
        server.receive_update(
            client_id=i,
            weights=client_weights,
            num_samples=num_samples,
            metrics=metrics
        )

        print(f"  Client {i}: {num_samples} samples, "
              f"loss={metrics['loss']:.2f}, "
              f"acc={metrics['accuracy']:.1f}%")

    # Get aggregated client metrics
    print("\nAggregated client metrics:")
    client_metrics = server.get_client_metrics()
    print(f"  Average Loss: {client_metrics['loss']:.4f}")
    print(f"  Average Accuracy: {client_metrics['accuracy']:.2f}%")

    # Test aggregation (using a simple average strategy)
    from strategy.fedavg.fedavg import federated_averaging

    print("\nAggregating weights...")
    server.aggregate_weights(federated_averaging, weighted=True)
    print("  ✓ Aggregation completed")

    print("\n" + "=" * 60)

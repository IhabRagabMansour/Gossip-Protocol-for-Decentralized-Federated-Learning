"""
Federated Learning Client
Handles local training and communication with server
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Tuple, Optional, List
import copy
import numpy as np


class Client:
    """
    Federated Learning Client

    Each client:
        - Has local private data
        - Receives global model from server
        - Trains on local data
        - Sends updates back to server
    """

    def __init__(
        self,
        client_id: int,
        local_dataset: Dataset,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        optimizer_name: str = "SGD",
        device: str = "cpu",
        **optimizer_kwargs
    ):
        """
        Initialize federated learning client

        Args:
            client_id: Unique identifier for this client
            local_dataset: Local private dataset
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
            optimizer_name: Name of optimizer ("SGD" or "Adam")
            device: Device to train on ("cpu", "cuda", or "mps")
            **optimizer_kwargs: Additional optimizer parameters
        """
        self.client_id = client_id
        self.local_dataset = local_dataset
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.optimizer_name = optimizer_name
        self.device = device
        self.optimizer_kwargs = optimizer_kwargs

        # Model (will be set by server)
        self.model = None
        self.optimizer = None

        # Create data loader
        self.train_loader = DataLoader(
            self.local_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if device == "cuda" else False,
            drop_last=True  # Drop incomplete batches to avoid BatchNorm errors
        )

        # Training metrics
        self.num_samples = len(self.local_dataset)

        # Energy tracking (for stochastic gossip)
        self.train_count = 0
        self.aggregate_count = 0
        self.idle_count = 0
        self.has_trained_model = False  # Track if client has trained at least once

        # Activity tracking (for weighted aggregation)
        self.last_active_round = -1  # Round when client last trained or aggregated (-1 = never)

        # Convergence tracking (for adaptive probabilities)
        self.loss_history: List[float] = []  # Training loss after each train action
        self.convergence_phase = "learning"  # "learning", "transitioning", or "converged"

    def set_model(self, model: nn.Module):
        """
        Set the model for this client
        Creates a deep copy to ensure each client has independent model

        Args:
            model: PyTorch model
        """
        # Create deep copy to avoid clients sharing the same model object
        self.model = copy.deepcopy(model).to(self.device)
        self._initialize_optimizer()

    def _initialize_optimizer(self):
        """Initialize optimizer for local training"""
        if self.optimizer_name.upper() == "SGD":
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=self.optimizer_kwargs.get('momentum', 0.9),
                weight_decay=self.optimizer_kwargs.get('weight_decay', 0.0001)
            )
        elif self.optimizer_name.upper() == "ADAM":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.optimizer_kwargs.get('weight_decay', 0.0001)
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def receive_model(self, global_weights: Dict[str, torch.Tensor]):
        """
        Receive global model weights from server

        Args:
            global_weights: State dict of global model
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")

        self.model.load_state_dict(global_weights)

    def train_local(
        self,
        epochs: int = 5,
        verbose: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, float]]:
        """
        Train model on local data

        Args:
            epochs: Number of local training epochs
            verbose: Print training progress

        Returns:
            Tuple of (updated_weights, num_samples, metrics)
                - updated_weights: Model weights after training
                - num_samples: Number of training samples
                - metrics: Dictionary of training metrics (loss, accuracy)
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")

        self.model.train()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                # Track metrics
                epoch_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                epoch_correct += pred.eq(target.view_as(pred)).sum().item()
                epoch_samples += data.size(0)

            # Epoch statistics
            avg_epoch_loss = epoch_loss / epoch_samples
            epoch_accuracy = 100.0 * epoch_correct / epoch_samples

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

            if verbose:
                print(
                    f"  Client {self.client_id} | "
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Loss: {avg_epoch_loss:.4f} | "
                    f"Accuracy: {epoch_accuracy:.2f}%"
                )

        # Calculate average metrics across all epochs
        avg_loss = total_loss / total_samples
        avg_accuracy = 100.0 * total_correct / total_samples

        metrics = {
            "loss": avg_loss,
            "accuracy": avg_accuracy
        }

        # Return updated weights
        updated_weights = copy.deepcopy(self.model.state_dict())

        return updated_weights, self.num_samples, metrics

    def evaluate(
        self,
        test_loader: DataLoader,
        verbose: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate model on test data

        Args:
            test_loader: DataLoader for test data
            verbose: Print evaluation results

        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")

        self.model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data)
                loss = criterion(output, target)

                total_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                total_correct += pred.eq(target.view_as(pred)).sum().item()
                total_samples += data.size(0)

        avg_loss = total_loss / total_samples
        accuracy = 100.0 * total_correct / total_samples

        if verbose:
            print(
                f"Client {self.client_id} | "
                f"Test Loss: {avg_loss:.4f} | "
                f"Test Accuracy: {accuracy:.2f}%"
            )

        return {
            "loss": avg_loss,
            "accuracy": accuracy
        }

    def get_num_samples(self) -> int:
        """Get number of training samples"""
        return self.num_samples

    def get_class_distribution(self) -> Dict[int, int]:
        """
        Get distribution of classes in local dataset

        Returns:
            Dictionary mapping class labels to counts
        """
        class_counts = {}

        for _, label in self.local_dataset:
            if isinstance(label, torch.Tensor):
                label = label.item()
            class_counts[label] = class_counts.get(label, 0) + 1

        return class_counts

    def increment_train_count(self, current_round: int = None):
        """
        Increment training operation counter

        Args:
            current_round: Current round number (for activity tracking)
        """
        self.train_count += 1
        self.has_trained_model = True
        if current_round is not None:
            self.last_active_round = current_round

    def increment_aggregate_count(self, current_round: int = None):
        """
        Increment aggregation operation counter

        Args:
            current_round: Current round number (for activity tracking)
        """
        self.aggregate_count += 1
        if current_round is not None:
            self.last_active_round = current_round

    def increment_idle_count(self):
        """Increment idle operation counter"""
        self.idle_count += 1

    def get_activity_stats(self, current_round: int) -> Dict[str, float]:
        """
        Get activity statistics for weighted aggregation

        Args:
            current_round: Current round number

        Returns:
            Dictionary with activity statistics
        """
        staleness = current_round - self.last_active_round if self.last_active_round >= 0 else current_round + 1
        return {
            "train_count": self.train_count,
            "aggregate_count": self.aggregate_count,
            "last_active_round": self.last_active_round,
            "staleness": staleness,
            "total_activity": self.train_count + self.aggregate_count
        }

    def record_training_loss(self, loss: float):
        """
        Record training loss for convergence detection

        Args:
            loss: Average training loss from a training round
        """
        self.loss_history.append(loss)

    def detect_convergence_phase(self, window_size: int = 5, improvement_threshold: float = 0.01) -> str:
        """
        Detect convergence phase based on recent loss history.

        Uses a sliding window over the loss history to measure relative improvement.
        - Learning: loss is still decreasing significantly
        - Transitioning: loss improvement is slowing down
        - Converged: loss has plateaued (very little improvement)

        Args:
            window_size: Number of recent losses to consider
            improvement_threshold: Relative improvement below which client is "converged"

        Returns:
            Phase string: "learning", "transitioning", or "converged"
        """
        if len(self.loss_history) < window_size:
            self.convergence_phase = "learning"
            return self.convergence_phase

        recent = self.loss_history[-window_size:]

        # Relative improvement: (first_in_window - last_in_window) / first_in_window
        first_loss = recent[0]
        last_loss = recent[-1]

        if first_loss <= 0:
            self.convergence_phase = "converged"
            return self.convergence_phase

        relative_improvement = (first_loss - last_loss) / first_loss

        if relative_improvement > improvement_threshold * 2:
            self.convergence_phase = "learning"
        elif relative_improvement > improvement_threshold:
            self.convergence_phase = "transitioning"
        else:
            self.convergence_phase = "converged"

        return self.convergence_phase

    def get_adaptive_probabilities(
        self,
        window_size: int = 5,
        improvement_threshold: float = 0.01,
        learning_probs: Tuple[float, float, float] = (0.5, 0.2, 0.3),
        transitioning_probs: Tuple[float, float, float] = (0.3, 0.4, 0.3),
        converged_probs: Tuple[float, float, float] = (0.15, 0.55, 0.3)
    ) -> Tuple[float, float, float]:
        """
        Get adaptive probabilities based on convergence phase.

        Args:
            window_size: Sliding window size for convergence detection
            improvement_threshold: Threshold for convergence detection
            learning_probs: (train, aggregate, idle) probabilities for learning phase
            transitioning_probs: (train, aggregate, idle) for transitioning phase
            converged_probs: (train, aggregate, idle) for converged phase

        Returns:
            Tuple of (train_prob, aggregate_prob, idle_prob)
        """
        phase = self.detect_convergence_phase(window_size, improvement_threshold)

        if phase == "learning":
            return learning_probs
        elif phase == "transitioning":
            return transitioning_probs
        else:  # converged
            return converged_probs

    def get_energy_stats(self, train_cost: float = 100.0, aggregate_cost: float = 5.0) -> Dict[str, float]:
        """
        Get energy consumption statistics

        Args:
            train_cost: Energy cost per training operation (default: 100.0)
            aggregate_cost: Energy cost per aggregation operation (default: 5.0)

        Returns:
            Dictionary with energy statistics
        """
        train_energy = self.train_count * train_cost
        aggregate_energy = self.aggregate_count * aggregate_cost
        total_energy = train_energy + aggregate_energy

        return {
            "train_count": self.train_count,
            "aggregate_count": self.aggregate_count,
            "idle_count": self.idle_count,
            "train_energy": train_energy,
            "aggregate_energy": aggregate_energy,
            "total_energy": total_energy,
            "total_operations": self.train_count + self.aggregate_count + self.idle_count
        }

    def reset_energy_stats(self):
        """Reset all energy tracking counters"""
        self.train_count = 0
        self.aggregate_count = 0
        self.idle_count = 0
        self.has_trained_model = False
        self.last_active_round = -1
        self.loss_history = []
        self.convergence_phase = "learning"

    def __repr__(self) -> str:
        """String representation"""
        return (
            f"Client(id={self.client_id}, "
            f"samples={self.num_samples}, "
            f"device={self.device})"
        )


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Client Test")
    print("=" * 60)

    # Create dummy dataset
    from torch.utils.data import TensorDataset
    import numpy as np

    # Create synthetic data
    np.random.seed(42)
    num_samples = 1000
    X = torch.randn(num_samples, 1, 28, 28)
    y = torch.randint(0, 10, (num_samples,))
    dataset = TensorDataset(X, y)

    # Create client
    client = Client(
        client_id=0,
        local_dataset=dataset,
        batch_size=64,
        learning_rate=0.01,
        optimizer_name="SGD",
        device="cpu"
    )

    print(f"\n{client}")
    print(f"Number of samples: {client.get_num_samples()}")

    # Create a simple model
    from models.model import create_model

    model = create_model("CNN", num_classes=10, input_channels=1)
    client.set_model(model)

    print("\nTraining locally...")
    weights, num_samples, metrics = client.train_local(epochs=2, verbose=True)

    print(f"\nTraining completed:")
    print(f"  Samples: {num_samples}")
    print(f"  Final Loss: {metrics['loss']:.4f}")
    print(f"  Final Accuracy: {metrics['accuracy']:.2f}%")

    print("\n" + "=" * 60)

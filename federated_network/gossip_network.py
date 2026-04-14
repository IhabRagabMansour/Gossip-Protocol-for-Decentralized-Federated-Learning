"""
Gossip Network for Decentralized Federated Learning
Manages peer-to-peer topology and coordinates gossip communication
"""

import torch
import random
import copy
from typing import List, Dict, Tuple
from torch.utils.data import DataLoader


class GossipNetwork:
    """
    Manages gossip protocol communication between clients

    Handles:
        - Building and managing network topology
        - Coordinating synchronous/asynchronous gossip rounds
        - Facilitating model exchange between peers
        - Evaluating distributed models
    """

    def __init__(
        self,
        clients: List,
        topology_type: str = "fully_connected",
        sync_mode: str = "sync",
        test_loader: DataLoader = None,
        device: str = "cpu",
        topology_params: Dict = None,
        stochastic_mode: bool = False,
        stochastic_params: Dict = None
    ):
        """
        Initialize gossip network

        Args:
            clients: List of Client instances
            topology_type: Network topology ("fully_connected", "ring", "random", "random_dynamic", "star")
            sync_mode: "sync", "async", or "stochastic"
            test_loader: DataLoader for evaluation
            device: Device for model operations
            topology_params: Additional topology-specific parameters
            stochastic_mode: Enable stochastic action selection (train/aggregate/idle)
            stochastic_params: Parameters for stochastic mode (probabilities, energy costs)
        """
        self.clients = clients
        self.num_clients = len(clients)
        self.topology_type = topology_type
        self.sync_mode = sync_mode
        self.test_loader = test_loader
        self.device = device
        self.topology_params = topology_params or {}

        # Stochastic mode configuration
        self.stochastic_mode = stochastic_mode or (sync_mode == "stochastic")
        self.stochastic_params = stochastic_params or {}

        # Default stochastic parameters
        if self.stochastic_mode:
            self.train_prob = self.stochastic_params.get('train_prob', 0.4)
            self.aggregate_prob = self.stochastic_params.get('aggregate_prob', 0.3)
            self.idle_prob = self.stochastic_params.get('idle_prob', 0.3)
            self.initial_train_only_rounds = self.stochastic_params.get('initial_train_only_rounds', 3)
            self.train_energy_cost = self.stochastic_params.get('train_energy_cost', 100.0)
            self.aggregate_energy_cost = self.stochastic_params.get('aggregate_energy_cost', 5.0)

            # Weighted aggregation parameters
            self.aggregation_weighting = self.stochastic_params.get('aggregation_weighting', 'equal')
            self.freshness_alpha = self.stochastic_params.get('freshness_alpha', 0.7)
            self.staleness_decay = self.stochastic_params.get('staleness_decay', 'linear')

            # Adaptive probability parameters
            self.adaptive_probs_enabled = self.stochastic_params.get('adaptive_probabilities', False)
            self.adaptive_window_size = self.stochastic_params.get('adaptive_window_size', 5)
            self.adaptive_improvement_threshold = self.stochastic_params.get('adaptive_improvement_threshold', 0.01)
            self.adaptive_learning_probs = tuple(self.stochastic_params.get('adaptive_learning_probs', [0.5, 0.2, 0.3]))
            self.adaptive_transitioning_probs = tuple(self.stochastic_params.get('adaptive_transitioning_probs', [0.3, 0.4, 0.3]))
            self.adaptive_converged_probs = tuple(self.stochastic_params.get('adaptive_converged_probs', [0.15, 0.55, 0.3]))

        # Check if topology is dynamic (changes each round)
        self.is_dynamic_topology = (topology_type == "random_dynamic")

        # Build topology (adjacency list)
        self.topology = self._build_topology()

        # Track history for logging
        self.history = {
            "rounds": [],
            "train_loss": [],
            "train_accuracy": [],
            "test_loss": [],
            "test_accuracy": [],
            "energy_stats": [],  # Track energy consumption per round
            # Per-client accuracy statistics
            "client_eval_rounds": [],  # Rounds where per-client evaluation was performed
            "client_accuracy_mean": [],
            "client_accuracy_std": [],
            "client_accuracy_min": [],
            "client_accuracy_max": [],
            "client_accuracy_p90": []
        }

        print(f"Gossip Network initialized:")
        print(f"  Topology: {topology_type}")
        print(f"  Mode: {sync_mode}")
        print(f"  Clients: {self.num_clients}")
        if self.is_dynamic_topology:
            print(f"  Dynamic: Neighbors change each round")
        if self.stochastic_mode:
            print(f"  Stochastic: Enabled (train={self.train_prob}, aggregate={self.aggregate_prob}, idle={self.idle_prob})")
            if hasattr(self, 'aggregation_weighting') and self.aggregation_weighting != 'equal':
                print(f"  Aggregation Weighting: {self.aggregation_weighting} (alpha={self.freshness_alpha}, decay={self.staleness_decay})")
            if self.adaptive_probs_enabled:
                print(f"  Adaptive Probabilities: Enabled (window={self.adaptive_window_size}, threshold={self.adaptive_improvement_threshold})")
                print(f"    Learning:      train={self.adaptive_learning_probs[0]}, agg={self.adaptive_learning_probs[1]}, idle={self.adaptive_learning_probs[2]}")
                print(f"    Transitioning: train={self.adaptive_transitioning_probs[0]}, agg={self.adaptive_transitioning_probs[1]}, idle={self.adaptive_transitioning_probs[2]}")
                print(f"    Converged:     train={self.adaptive_converged_probs[0]}, agg={self.adaptive_converged_probs[1]}, idle={self.adaptive_converged_probs[2]}")

    def _build_topology(self) -> Dict[int, List[int]]:
        """
        Build network topology (adjacency list)

        Returns:
            Dictionary mapping client_id to list of neighbor client_ids
        """
        if self.topology_type == "fully_connected":
            return self._build_fully_connected()
        elif self.topology_type == "ring":
            return self._build_ring()
        elif self.topology_type == "random":
            return self._build_random()
        elif self.topology_type == "random_dynamic":
            return self._build_random()  # Same logic, but will be rebuilt each round
        elif self.topology_type == "star":
            return self._build_star()
        else:
            raise ValueError(f"Unknown topology: {self.topology_type}")

    def _build_fully_connected(self) -> Dict[int, List[int]]:
        """
        Build fully connected topology
        Each client connects to all other clients
        """
        topology = {}
        for i in range(self.num_clients):
            topology[i] = [j for j in range(self.num_clients) if j != i]

        print(f"  Connections per client: {self.num_clients - 1}")
        return topology

    def _build_ring(self) -> Dict[int, List[int]]:
        """
        Build ring topology
        Each client connects to K neighbors on each side
        """
        neighbors = self.topology_params.get('neighbors', 2)
        topology = {}

        for i in range(self.num_clients):
            neighbors_list = []
            for offset in range(1, neighbors + 1):
                # Add neighbors on both sides
                left = (i - offset) % self.num_clients
                right = (i + offset) % self.num_clients
                if left not in neighbors_list:
                    neighbors_list.append(left)
                if right not in neighbors_list and right != left:
                    neighbors_list.append(right)
            topology[i] = neighbors_list

        print(f"  Connections per client: {len(topology[0])}")
        return topology

    def _build_random(self) -> Dict[int, List[int]]:
        """
        Build random topology
        Each client connects to K random neighbors

        Note:
        - For "random" topology: neighbors are fixed after initial build
        - For "random_dynamic" topology: this is called each round to change neighbors
        """
        neighbors_count = self.topology_params.get('neighbors_per_round', 3)
        topology = {}

        for i in range(self.num_clients):
            # Select random neighbors (excluding self)
            possible_neighbors = [j for j in range(self.num_clients) if j != i]
            num_to_select = min(neighbors_count, len(possible_neighbors))
            topology[i] = random.sample(possible_neighbors, num_to_select)

        if not hasattr(self, 'topology'):  # Only print during initialization
            print(f"  Connections per client: ~{neighbors_count}")
        return topology

    def _build_star(self) -> Dict[int, List[int]]:
        """
        Build star topology
        One hub client connects to all, others connect only to hub
        """
        hub_id = self.topology_params.get('hub_client_id', 0)
        topology = {}

        for i in range(self.num_clients):
            if i == hub_id:
                # Hub connects to everyone
                topology[i] = [j for j in range(self.num_clients) if j != i]
            else:
                # Others only connect to hub
                topology[i] = [hub_id]

        print(f"  Hub client: {hub_id}")
        return topology

    def get_topology(self) -> Dict[int, List[int]]:
        """Get current topology"""
        return self.topology

    def get_neighbors(self, client_id: int) -> List[int]:
        """Get neighbors for a specific client"""
        return self.topology.get(client_id, [])

    def _select_stochastic_actions(self, round_num: int) -> Dict[int, str]:
        """
        Select random action for each client (stochastic gossip)

        When adaptive probabilities are enabled, each client uses its own
        convergence-aware probabilities instead of the global defaults.

        Args:
            round_num: Current round number

        Returns:
            Dictionary mapping client_id to action ("train", "aggregate", or "idle")
        """
        actions = {}

        for client_id, client in enumerate(self.clients):
            # Determine per-client probabilities
            if self.adaptive_probs_enabled and round_num > self.initial_train_only_rounds and client.has_trained_model:
                # Use adaptive probabilities based on convergence phase
                train_p, agg_p, idle_p = client.get_adaptive_probabilities(
                    window_size=self.adaptive_window_size,
                    improvement_threshold=self.adaptive_improvement_threshold,
                    learning_probs=self.adaptive_learning_probs,
                    transitioning_probs=self.adaptive_transitioning_probs,
                    converged_probs=self.adaptive_converged_probs
                )
            else:
                # Use global default probabilities
                train_p = self.train_prob
                agg_p = self.aggregate_prob
                idle_p = self.idle_prob

            # Initial rounds: only train or idle (no aggregate yet)
            if round_num <= self.initial_train_only_rounds:
                total = train_p + idle_p
                normalized_train_prob = train_p / total

                action = random.choices(
                    ["train", "idle"],
                    weights=[normalized_train_prob, 1 - normalized_train_prob]
                )[0]
            else:
                # Later rounds: client can only aggregate if it has trained before
                if client.has_trained_model:
                    action = random.choices(
                        ["train", "aggregate", "idle"],
                        weights=[train_p, agg_p, idle_p]
                    )[0]
                else:
                    total = train_p + idle_p
                    normalized_train_prob = train_p / total
                    action = random.choices(
                        ["train", "idle"],
                        weights=[normalized_train_prob, 1 - normalized_train_prob]
                    )[0]

            actions[client_id] = action

        return actions

    def run_gossip_round(
        self,
        round_num: int,
        local_epochs: int,
        aggregation_fn,
        verbose: bool = False
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Execute one round of gossip protocol

        Args:
            round_num: Current round number
            local_epochs: Number of local training epochs
            aggregation_fn: Function for aggregating peer models
            verbose: Print detailed logs

        Returns:
            Tuple of (train_metrics, test_metrics)
        """
        if self.stochastic_mode or self.sync_mode == "stochastic":
            return self._run_stochastic_gossip_round(
                round_num, local_epochs, aggregation_fn, verbose
            )
        elif self.sync_mode == "sync":
            return self._run_sync_gossip_round(
                round_num, local_epochs, aggregation_fn, verbose
            )
        else:
            return self._run_async_gossip_round(
                round_num, local_epochs, aggregation_fn, verbose
            )

    def _run_sync_gossip_round(
        self,
        round_num: int,
        local_epochs: int,
        aggregation_fn,
        verbose: bool
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Execute synchronous gossip round

        All clients:
        1. Train locally
        2. Exchange models with neighbors
        3. Aggregate received models
        All clients move together in lockstep
        """
        # Phase 0: Rebuild topology if dynamic
        if self.is_dynamic_topology:
            self.topology = self._build_random()
            if verbose:
                print(f"  [Round {round_num}] Rebuilt dynamic topology")

        # Phase 1: All clients train locally
        client_metrics = []

        for client in self.clients:
            weights, num_samples, metrics = client.train_local(
                epochs=local_epochs,
                verbose=verbose
            )
            client_metrics.append(metrics)

        # Phase 2: Store all client models before aggregation
        client_models = []
        for client in self.clients:
            client_models.append(copy.deepcopy(client.model.state_dict()))

        # Phase 3: Each client aggregates with neighbors
        for client_id, client in enumerate(self.clients):
            # Get neighbor models
            neighbor_ids = self.topology[client_id]
            peer_updates = []

            # Add own model
            peer_updates.append({
                "weights": client_models[client_id],
                "num_samples": client.get_num_samples()
            })

            # Add neighbor models
            for neighbor_id in neighbor_ids:
                peer_updates.append({
                    "weights": client_models[neighbor_id],
                    "num_samples": self.clients[neighbor_id].get_num_samples()
                })

            # Aggregate
            aggregated_weights = aggregation_fn(peer_updates, weighted=True)

            # Update client model
            client.model.load_state_dict(aggregated_weights)

        # Calculate training metrics (average across all clients)
        total_samples = sum(c.get_num_samples() for c in self.clients)
        avg_train_loss = sum(
            m["loss"] * self.clients[i].get_num_samples()
            for i, m in enumerate(client_metrics)
        ) / total_samples

        avg_train_acc = sum(
            m["accuracy"] * self.clients[i].get_num_samples()
            for i, m in enumerate(client_metrics)
        ) / total_samples

        train_metrics = {
            "loss": avg_train_loss,
            "accuracy": avg_train_acc
        }

        # Evaluate (average all client models)
        test_metrics = self.evaluate()

        return train_metrics, test_metrics

    def _run_async_gossip_round(
        self,
        round_num: int,
        local_epochs: int,
        aggregation_fn,
        verbose: bool
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Execute asynchronous gossip round

        Clients exchange at different times (simulated)
        For now, implement as randomized sync (placeholder for true async)
        """
        # Placeholder: implement true async later
        # For now, use sync with random delays (simplified)
        return self._run_sync_gossip_round(
            round_num, local_epochs, aggregation_fn, verbose
        )

    def _run_stochastic_gossip_round(
        self,
        round_num: int,
        local_epochs: int,
        aggregation_fn,
        verbose: bool
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Execute stochastic gossip round

        Each client randomly chooses to train, aggregate, or idle
        Initial rounds: only train or idle (no aggregate)
        Later rounds: all three actions available

        Returns train/aggregate/idle statistics for energy tracking
        """
        # Phase 0: Rebuild topology if dynamic
        if self.is_dynamic_topology:
            self.topology = self._build_random()
            if verbose:
                print(f"  [Round {round_num}] Rebuilt dynamic topology")

        # Phase 1: Select stochastic actions for each client
        actions = self._select_stochastic_actions(round_num)

        # Count actions for statistics
        action_counts = {"train": 0, "aggregate": 0, "idle": 0}
        for action in actions.values():
            action_counts[action] += 1

        if verbose:
            print(f"  [Round {round_num}] Actions: Train={action_counts['train']}, "
                  f"Aggregate={action_counts['aggregate']}, Idle={action_counts['idle']}")

            # Print convergence phase summary when adaptive probabilities are enabled
            if self.adaptive_probs_enabled and round_num > self.initial_train_only_rounds:
                phase_counts = {"learning": 0, "transitioning": 0, "converged": 0}
                for client in self.clients:
                    if client.has_trained_model:
                        phase_counts[client.convergence_phase] += 1
                print(f"  [Round {round_num}] Convergence Phases: "
                      f"Learning={phase_counts['learning']}, "
                      f"Transitioning={phase_counts['transitioning']}, "
                      f"Converged={phase_counts['converged']}")

        # Phase 2: Execute training for clients assigned "train" action
        client_metrics = []
        trained_clients = []

        for client_id, client in enumerate(self.clients):
            if actions[client_id] == "train":
                weights, num_samples, metrics = client.train_local(
                    epochs=local_epochs,
                    verbose=verbose
                )
                client_metrics.append((client_id, metrics))
                trained_clients.append(client_id)
                client.increment_train_count(round_num)  # Track energy and activity
                client.record_training_loss(metrics["loss"])  # Track loss for convergence detection
            elif actions[client_id] == "idle":
                client.increment_idle_count()  # Track energy

        # Phase 3: Snapshot models of trained clients
        client_models = {}
        for client_id, client in enumerate(self.clients):
            if client.has_trained_model:  # Only snapshot if client has a trained model
                client_models[client_id] = copy.deepcopy(client.model.state_dict())

        # Phase 4: Execute aggregation for clients assigned "aggregate" action
        for client_id, client in enumerate(self.clients):
            if actions[client_id] == "aggregate" and client.has_trained_model:
                # Get neighbors from topology
                neighbor_ids = self.topology[client_id]

                # Filter neighbors to only those with trained models
                valid_neighbor_ids = [nid for nid in neighbor_ids if nid in client_models]

                # Collect peer updates (only from clients who have trained models)
                peer_updates = []

                # Add own model
                if client_id in client_models:
                    peer_updates.append({
                        'weights': client_models[client_id],
                        'num_samples': client.get_num_samples(),
                        'client_id': client_id
                    })

                # Add neighbor models (only if they have trained)
                for neighbor_id in valid_neighbor_ids:
                    peer_updates.append({
                        'weights': client_models[neighbor_id],
                        'num_samples': self.clients[neighbor_id].get_num_samples(),
                        'client_id': neighbor_id
                    })

                # Only aggregate if we have at least 2 models (own + at least 1 neighbor)
                if len(peer_updates) >= 2:
                    # Check if weighted aggregation is enabled
                    if hasattr(self, 'aggregation_weighting') and self.aggregation_weighting != 'equal':
                        # Calculate weights based on freshness and activity
                        neighbor_weights = self._calculate_neighbor_weights(
                            client_id, valid_neighbor_ids, round_num
                        )
                        aggregated_weights = self._weighted_aggregate(peer_updates, neighbor_weights)

                        if verbose:
                            weight_str = ", ".join([f"C{cid}:{w:.2f}" for cid, w in neighbor_weights.items()])
                            print(f"    Client {client_id} aggregating with weights: [{weight_str}]")
                    else:
                        # Use standard equal-weight aggregation
                        aggregated_weights = aggregation_fn(peer_updates, weighted=True)

                    client.model.load_state_dict(aggregated_weights)
                    client.increment_aggregate_count(round_num)  # Track energy and activity

        # Phase 5: Calculate training metrics (only from clients who trained this round)
        if client_metrics:
            total_samples = sum(self.clients[cid].get_num_samples() for cid, _ in client_metrics)

            avg_train_loss = sum(
                m["loss"] * self.clients[cid].get_num_samples()
                for cid, m in client_metrics
            ) / total_samples if total_samples > 0 else 0.0

            avg_train_acc = sum(
                m["accuracy"] * self.clients[cid].get_num_samples()
                for cid, m in client_metrics
            ) / total_samples if total_samples > 0 else 0.0
        else:
            avg_train_loss = 0.0
            avg_train_acc = 0.0

        train_metrics = {
            "loss": avg_train_loss,
            "accuracy": avg_train_acc,
            "trained_clients": action_counts["train"],
            "aggregated_clients": action_counts["aggregate"],
            "idle_clients": action_counts["idle"]
        }

        # Phase 6: Evaluate (average all client models that have been trained)
        test_metrics = self.evaluate()

        # Phase 7: Calculate and store energy statistics
        energy_stats = self._calculate_energy_stats()
        self.history["energy_stats"].append(energy_stats)

        return train_metrics, test_metrics

    def _calculate_energy_stats(self) -> Dict[str, float]:
        """
        Calculate total energy consumption across all clients

        Returns:
            Dictionary with energy statistics
        """
        total_train_count = 0
        total_aggregate_count = 0
        total_idle_count = 0
        total_energy = 0.0

        for client in self.clients:
            stats = client.get_energy_stats(
                train_cost=self.train_energy_cost,
                aggregate_cost=self.aggregate_energy_cost
            )
            total_train_count += stats["train_count"]
            total_aggregate_count += stats["aggregate_count"]
            total_idle_count += stats["idle_count"]
            total_energy += stats["total_energy"]

        return {
            "total_train_count": total_train_count,
            "total_aggregate_count": total_aggregate_count,
            "total_idle_count": total_idle_count,
            "total_energy": total_energy,
            "avg_energy_per_client": total_energy / self.num_clients if self.num_clients > 0 else 0.0
        }

    def _calculate_neighbor_weights(
        self,
        client_id: int,
        neighbor_ids: List[int],
        current_round: int
    ) -> Dict[int, float]:
        """
        Calculate weights for each neighbor based on freshness and activity

        Args:
            client_id: ID of the client performing aggregation
            neighbor_ids: List of neighbor client IDs
            current_round: Current round number

        Returns:
            Dictionary mapping client_id to weight (including self)
        """
        if not hasattr(self, 'aggregation_weighting') or self.aggregation_weighting == 'equal':
            # Equal weighting (default)
            all_ids = [client_id] + list(neighbor_ids)
            equal_weight = 1.0 / len(all_ids)
            return {cid: equal_weight for cid in all_ids}

        # Calculate activity-based weights
        raw_weights = {}
        all_ids = [client_id] + list(neighbor_ids)

        # Find max training count for normalization
        max_train_count = max(
            self.clients[cid].train_count for cid in all_ids
            if self.clients[cid].has_trained_model
        )
        max_train_count = max(max_train_count, 1)  # Avoid division by zero

        for cid in all_ids:
            client = self.clients[cid]

            if not client.has_trained_model:
                raw_weights[cid] = 0.0
                continue

            # Calculate staleness
            staleness = current_round - client.last_active_round if client.last_active_round >= 0 else current_round + 1

            # Calculate freshness factor based on decay type
            if self.staleness_decay == 'exponential':
                decay_rate = 0.5  # Configurable decay rate
                freshness = decay_rate ** staleness
            else:  # linear decay (default)
                freshness = 1.0 / (1.0 + staleness)

            # Calculate experience factor (normalized by max training count)
            experience = client.train_count / max_train_count

            # Combine freshness and experience with alpha weighting
            alpha = self.freshness_alpha
            raw_weight = alpha * freshness + (1.0 - alpha) * experience

            raw_weights[cid] = raw_weight

        # Normalize weights to sum to 1
        total_weight = sum(raw_weights.values())
        if total_weight > 0:
            normalized_weights = {cid: w / total_weight for cid, w in raw_weights.items()}
        else:
            # Fallback to equal weights if all weights are zero
            equal_weight = 1.0 / len(all_ids)
            normalized_weights = {cid: equal_weight for cid in all_ids}

        return normalized_weights

    def _weighted_aggregate(
        self,
        peer_updates: List[Dict],
        weights: Dict[int, float]
    ) -> Dict[str, torch.Tensor]:
        """
        Perform weighted aggregation of peer models

        Args:
            peer_updates: List of dicts with 'weights', 'num_samples', and 'client_id'
            weights: Dictionary mapping client_id to aggregation weight

        Returns:
            Aggregated model weights
        """
        from collections import OrderedDict

        # Initialize aggregated weights
        aggregated = OrderedDict()

        for update in peer_updates:
            client_id = update.get('client_id')
            model_weights = update['weights']
            agg_weight = weights.get(client_id, 1.0 / len(peer_updates))

            for key, value in model_weights.items():
                if key not in aggregated:
                    aggregated[key] = torch.zeros_like(value, dtype=torch.float32)
                aggregated[key] += agg_weight * value.float()

        return aggregated

    def evaluate(self, method: str = "average_all") -> Dict[str, float]:
        """
        Evaluate gossip network performance

        Args:
            method: Evaluation method
                - "average_all": Average all client models and evaluate
                - "best_client": Evaluate best performing client
                - "all_clients": Evaluate each client separately

        Returns:
            Dictionary with evaluation metrics
        """
        if method == "average_all":
            return self._evaluate_averaged_model()
        elif method == "best_client":
            return self._evaluate_best_client()
        elif method == "all_clients":
            return self._evaluate_all_clients()
        else:
            raise ValueError(f"Unknown evaluation method: {method}")

    def _evaluate_averaged_model(self) -> Dict[str, float]:
        """
        Evaluate average of all client models
        Fair comparison with centralized FedAvg
        """
        if self.test_loader is None:
            return {"loss": 0.0, "accuracy": 0.0}

        # Average all client models
        averaged_weights = self._average_client_models()

        # Create temporary model for evaluation
        temp_model = copy.deepcopy(self.clients[0].model)
        temp_model.load_state_dict(averaged_weights)
        temp_model.eval()

        criterion = torch.nn.CrossEntropyLoss()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = temp_model(data)
                loss = criterion(output, target)

                total_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                total_correct += pred.eq(target.view_as(pred)).sum().item()
                total_samples += data.size(0)

        avg_loss = total_loss / total_samples
        accuracy = 100.0 * total_correct / total_samples

        return {
            "loss": avg_loss,
            "accuracy": accuracy
        }

    def _average_client_models(self):
        """Average all client model weights"""
        from collections import OrderedDict
        from strategy.fedavg.fedavg import federated_averaging

        # Collect all client models
        client_updates = []
        for client in self.clients:
            client_updates.append({
                "weights": client.model.state_dict(),
                "num_samples": client.get_num_samples()
            })

        # Use FedAvg to average
        return federated_averaging(client_updates, weighted=True)

    def _evaluate_best_client(self) -> Dict[str, float]:
        """Evaluate the best performing client model"""
        # Placeholder: evaluate each client and return best
        return self._evaluate_averaged_model()

    def _evaluate_all_clients(self) -> Dict[str, float]:
        """Evaluate each client and return average"""
        # Placeholder: return averaged evaluation for now
        return self._evaluate_averaged_model()

    def evaluate_per_client(self) -> Dict[str, float]:
        """
        Evaluate each client's model individually on the test set
        and calculate statistics (mean, std, min, max, 90th percentile)

        Returns:
            Dictionary with per-client accuracy statistics
        """
        import numpy as np

        if self.test_loader is None:
            return {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p90": 0.0,
                "individual_accuracies": []
            }

        client_accuracies = []
        criterion = torch.nn.CrossEntropyLoss()

        # Evaluate each client's model on the test set
        for client in self.clients:
            if client.model is None:
                continue

            # Only evaluate clients that have trained at least once (for stochastic mode)
            if self.stochastic_mode and not client.has_trained_model:
                continue

            client.model.eval()
            total_correct = 0
            total_samples = 0

            with torch.no_grad():
                for data, target in self.test_loader:
                    data, target = data.to(self.device), target.to(self.device)

                    output = client.model(data)
                    pred = output.argmax(dim=1, keepdim=True)
                    total_correct += pred.eq(target.view_as(pred)).sum().item()
                    total_samples += data.size(0)

            if total_samples > 0:
                accuracy = 100.0 * total_correct / total_samples
                client_accuracies.append(accuracy)

        # Calculate statistics
        if len(client_accuracies) == 0:
            return {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p90": 0.0,
                "individual_accuracies": []
            }

        accuracies_array = np.array(client_accuracies)

        return {
            "mean": float(np.mean(accuracies_array)),
            "std": float(np.std(accuracies_array)),
            "min": float(np.min(accuracies_array)),
            "max": float(np.max(accuracies_array)),
            "p90": float(np.percentile(accuracies_array, 90)),
            "individual_accuracies": client_accuracies
        }

    def analyze_stragglers(self, percentile_threshold: float = 90.0) -> Dict:
        """
        Analyze clients below a certain percentile (stragglers) vs top performers.

        Compares training activity, aggregation activity, idle time, and class
        distribution between struggling clients and top performers.

        Args:
            percentile_threshold: Percentile to use as threshold (default 90)

        Returns:
            Dictionary with detailed straggler analysis
        """
        import numpy as np

        if self.test_loader is None:
            return {}

        # Evaluate each client individually
        client_data = []

        for client in self.clients:
            if client.model is None:
                continue
            if self.stochastic_mode and not client.has_trained_model:
                continue

            # Evaluate this client
            client.model.eval()
            total_correct = 0
            total_samples = 0

            with torch.no_grad():
                for data, target in self.test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = client.model(data)
                    pred = output.argmax(dim=1, keepdim=True)
                    total_correct += pred.eq(target.view_as(pred)).sum().item()
                    total_samples += data.size(0)

            if total_samples > 0:
                accuracy = 100.0 * total_correct / total_samples

                # Get class distribution
                class_dist = client.get_class_distribution()
                classes = sorted(class_dist.keys())

                client_data.append({
                    "client_id": client.client_id,
                    "accuracy": accuracy,
                    "train_count": client.train_count,
                    "aggregate_count": client.aggregate_count,
                    "idle_count": client.idle_count,
                    "total_activity": client.train_count + client.aggregate_count,
                    "last_active_round": client.last_active_round,
                    "classes": classes,
                    "num_samples": client.num_samples
                })

        if len(client_data) == 0:
            return {}

        # Calculate percentile threshold
        accuracies = [c["accuracy"] for c in client_data]
        p_threshold = float(np.percentile(accuracies, percentile_threshold))

        # Separate stragglers and top performers
        stragglers = [c for c in client_data if c["accuracy"] < p_threshold]
        top_performers = [c for c in client_data if c["accuracy"] >= p_threshold]

        # Calculate group statistics
        def calc_group_stats(group):
            if len(group) == 0:
                return {
                    "count": 0,
                    "avg_accuracy": 0.0,
                    "avg_train_count": 0.0,
                    "avg_aggregate_count": 0.0,
                    "avg_idle_count": 0.0,
                    "avg_total_activity": 0.0
                }
            return {
                "count": len(group),
                "avg_accuracy": np.mean([c["accuracy"] for c in group]),
                "avg_train_count": np.mean([c["train_count"] for c in group]),
                "avg_aggregate_count": np.mean([c["aggregate_count"] for c in group]),
                "avg_idle_count": np.mean([c["idle_count"] for c in group]),
                "avg_total_activity": np.mean([c["total_activity"] for c in group])
            }

        straggler_stats = calc_group_stats(stragglers)
        top_stats = calc_group_stats(top_performers)

        return {
            "percentile_threshold": percentile_threshold,
            "accuracy_threshold": p_threshold,
            "stragglers": stragglers,
            "top_performers": top_performers,
            "straggler_stats": straggler_stats,
            "top_performer_stats": top_stats
        }

    def print_straggler_analysis(self, percentile_threshold: float = 90.0):
        """
        Print detailed straggler analysis to console.

        Args:
            percentile_threshold: Percentile to use as threshold (default 90)
        """
        analysis = self.analyze_stragglers(percentile_threshold)

        if not analysis:
            print("No straggler analysis available.")
            return

        print("\n" + "=" * 70)
        print(f"STRAGGLER ANALYSIS (Clients Below P{int(percentile_threshold)})")
        print("=" * 70)
        print(f"P{int(percentile_threshold)} Accuracy Threshold: {analysis['accuracy_threshold']:.2f}%")
        print()

        # Print stragglers
        stragglers = analysis["stragglers"]
        if stragglers:
            print(f"STRAGGLERS ({len(stragglers)} clients below P{int(percentile_threshold)}):")
            print("-" * 70)
            for c in sorted(stragglers, key=lambda x: x["accuracy"]):
                classes_str = ",".join(map(str, c["classes"]))
                print(f"  Client {c['client_id']:2d}: Acc={c['accuracy']:5.2f}%, "
                      f"Train={c['train_count']:2d}, Agg={c['aggregate_count']:2d}, "
                      f"Idle={c['idle_count']:2d}, Classes=[{classes_str}]")
        else:
            print("No stragglers found.")
        print()

        # Print top performers
        top_performers = analysis["top_performers"]
        if top_performers:
            print(f"TOP PERFORMERS ({len(top_performers)} clients at/above P{int(percentile_threshold)}):")
            print("-" * 70)
            for c in sorted(top_performers, key=lambda x: x["accuracy"], reverse=True):
                classes_str = ",".join(map(str, c["classes"]))
                print(f"  Client {c['client_id']:2d}: Acc={c['accuracy']:5.2f}%, "
                      f"Train={c['train_count']:2d}, Agg={c['aggregate_count']:2d}, "
                      f"Idle={c['idle_count']:2d}, Classes=[{classes_str}]")
        print()

        # Print comparison
        s_stats = analysis["straggler_stats"]
        t_stats = analysis["top_performer_stats"]

        print("COMPARISON:")
        print("-" * 70)
        print(f"{'Metric':<25} {'Stragglers':>15} {'Top Performers':>15} {'Difference':>15}")
        print("-" * 70)

        metrics = [
            ("Avg Accuracy (%)", "avg_accuracy", "%"),
            ("Avg Train Count", "avg_train_count", ""),
            ("Avg Aggregate Count", "avg_aggregate_count", ""),
            ("Avg Idle Count", "avg_idle_count", ""),
            ("Avg Total Activity", "avg_total_activity", "")
        ]

        for label, key, suffix in metrics:
            s_val = s_stats[key]
            t_val = t_stats[key]
            diff = t_val - s_val
            diff_str = f"+{diff:.1f}" if diff >= 0 else f"{diff:.1f}"
            print(f"{label:<25} {s_val:>14.1f}{suffix} {t_val:>14.1f}{suffix} {diff_str:>15}")

        print("=" * 70)

        # Print insights
        print("\nINSIGHTS:")
        print("-" * 70)

        if s_stats["count"] > 0 and t_stats["count"] > 0:
            train_diff = t_stats["avg_train_count"] - s_stats["avg_train_count"]
            agg_diff = t_stats["avg_aggregate_count"] - s_stats["avg_aggregate_count"]
            idle_diff = s_stats["avg_idle_count"] - t_stats["avg_idle_count"]

            if train_diff > 2:
                print(f"  - Stragglers trained {train_diff:.1f} fewer times on average")
            if agg_diff > 2:
                print(f"  - Stragglers aggregated {agg_diff:.1f} fewer times on average")
            if idle_diff > 2:
                print(f"  - Stragglers were idle {idle_diff:.1f} more times on average")

            # Check class overlap
            straggler_classes = set()
            for c in stragglers:
                straggler_classes.update(c["classes"])

            top_classes = set()
            for c in top_performers:
                top_classes.update(c["classes"])

            unique_to_stragglers = straggler_classes - top_classes
            unique_to_top = top_classes - straggler_classes

            if unique_to_stragglers:
                print(f"  - Classes unique to stragglers: {sorted(unique_to_stragglers)}")
            if unique_to_top:
                print(f"  - Classes unique to top performers: {sorted(unique_to_top)}")

            if abs(train_diff) <= 2 and abs(agg_diff) <= 2:
                print("  - Activity levels are similar; class distribution may be the main factor")

        print("=" * 70)

    def update_history(
        self,
        round_num: int,
        train_metrics: Dict[str, float],
        test_metrics: Dict[str, float],
        client_stats: Dict[str, float] = None
    ):
        """Update training history"""
        self.history["rounds"].append(round_num)
        self.history["train_loss"].append(train_metrics["loss"])
        self.history["train_accuracy"].append(train_metrics["accuracy"])
        self.history["test_loss"].append(test_metrics["loss"])
        self.history["test_accuracy"].append(test_metrics["accuracy"])

        # Update per-client statistics if provided
        if client_stats is not None:
            self.history["client_eval_rounds"].append(round_num)
            self.history["client_accuracy_mean"].append(client_stats.get("mean", 0.0))
            self.history["client_accuracy_std"].append(client_stats.get("std", 0.0))
            self.history["client_accuracy_min"].append(client_stats.get("min", 0.0))
            self.history["client_accuracy_max"].append(client_stats.get("max", 0.0))
            self.history["client_accuracy_p90"].append(client_stats.get("p90", 0.0))

    def get_history(self) -> Dict:
        """Get training history"""
        return self.history

    def print_topology_stats(self):
        """Print topology statistics"""
        print("\n" + "=" * 60)
        print("Gossip Topology Statistics")
        print("=" * 60)
        print(f"Topology type: {self.topology_type}")
        print(f"Total clients: {self.num_clients}")

        connections = [len(neighbors) for neighbors in self.topology.values()]
        print(f"Average connections: {sum(connections) / len(connections):.2f}")
        print(f"Min connections: {min(connections)}")
        print(f"Max connections: {max(connections)}")
        print("=" * 60)

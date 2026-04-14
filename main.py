"""
Main Federated Learning Simulation
Orchestrates the entire federated learning process
"""

import torch
import numpy as np
import random
import copy
from torch.utils.data import DataLoader

# Import configuration
from config_loader import config

# Import data components
from data.dataset_loader import DatasetLoader
from data.utils import DataPartitioner, print_partition_stats

# Import model
from models.model import create_model

# Import federated network
from federated_network.server import Server
from federated_network.client import Client
from federated_network.gossip_network import GossipNetwork

# Import strategy
from strategy.fedavg.fedavg import federated_averaging
from strategy.gossip_aggregation import get_gossip_aggregation

# Import logging and plotting
from logs.logging import FederatedLogger
from plots.plot import FederatedPlotter


def set_seed(seed: int):
    """
    Set random seed for reproducibility

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """
    Get the appropriate device for training

    Returns:
        Device string ('cuda', 'mps', or 'cpu')
    """
    device_config = config.experiment.device

    if device_config == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    else:
        return device_config


def prepare_data():
    """
    Prepare and partition datasets for federated learning

    Returns:
        Tuple of (client_datasets, test_loader, dataset_info)
    """
    print("\n" + "=" * 60)
    print("Preparing Data")
    print("=" * 60)

    # Load dataset
    dataset_name = config.data.dataset
    data_path = config.data.data_path

    print(f"Loading {dataset_name} dataset...")
    loader = DatasetLoader(dataset_name, data_path)
    train_dataset, test_dataset = loader.load_data(download=True)

    dataset_info = loader.get_dataset_info()
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")

    # Create test loader for server
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=2
    )

    # Partition data for clients
    print(f"\nPartitioning data for {config.clients.total} clients...")
    partitioner = DataPartitioner(
        train_dataset,
        num_clients=config.clients.total,
        seed=config.experiment.seed
    )

    # Choose partition method
    if config.data.iid:
        print("  Using IID partition")
        client_datasets, client_indices = partitioner.create_client_datasets("iid")
    else:
        strategy = config.data.non_iid.strategy
        print(f"  Using Non-IID partition ({strategy})")

        if strategy == "class_based":
            client_datasets, client_indices = partitioner.create_client_datasets(
                "class_based",
                classes_per_client=config.data.non_iid.classes_per_client
            )
        elif strategy == "dirichlet":
            client_datasets, client_indices = partitioner.create_client_datasets(
                "dirichlet",
                alpha=config.data.non_iid.alpha,
                min_samples=config.data.non_iid.min_samples
            )
        else:
            raise ValueError(f"Unknown Non-IID strategy: {strategy}")

    # Print partition statistics
    stats = partitioner.get_partition_stats(client_indices)
    print_partition_stats(stats)

    return client_datasets, test_loader, dataset_info


def create_model_and_server(dataset_info, device, test_loader):
    """
    Create global model and initialize server

    Args:
        dataset_info: Dataset information dictionary
        device: Device to use
        test_loader: Test data loader

    Returns:
        Server instance
    """
    print("\n" + "=" * 60)
    print("Initializing Model and Server")
    print("=" * 60)

    # Create model
    model = create_model(
        model_name=config.model.architecture,
        num_classes=dataset_info["num_classes"],
        input_channels=dataset_info["input_channels"],
        input_size=dataset_info["input_size"],
        conv_channels=config.model.cnn.conv_channels,
        fc_hidden=config.model.cnn.fc_hidden,
        dropout=config.model.cnn.dropout,
        depth=config.model.resnet.depth,
        pretrained=config.model.resnet.pretrained
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model: {config.model.architecture}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Create server
    server = Server(
        global_model=model,
        test_loader=test_loader,
        device=device
    )

    print(f"Server initialized on {device}")

    return server


def create_clients(client_datasets, device):
    """
    Create client instances

    Args:
        client_datasets: List of client datasets
        device: Device to use

    Returns:
        List of Client instances
    """
    print("\n" + "=" * 60)
    print("Creating Clients")
    print("=" * 60)

    clients = []

    for client_id, dataset in enumerate(client_datasets):
        client = Client(
            client_id=client_id,
            local_dataset=dataset,
            batch_size=config.training.batch_size,
            learning_rate=config.training.learning_rate,
            optimizer_name=config.training.optimizer,
            device=device,
            momentum=config.training.momentum,
            weight_decay=config.training.weight_decay
        )
        clients.append(client)

    print(f"Created {len(clients)} clients")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Optimizer: {config.training.optimizer}")

    return clients


def run_federated_learning(server, clients, logger, plotter):
    """
    Main federated learning loop

    Args:
        server: Server instance
        clients: List of client instances
        logger: Logger instance
        plotter: Plotter instance
    """
    print("\n" + "=" * 60)
    print("Starting Federated Learning")
    print("=" * 60)

    num_rounds = config.training.global_rounds
    local_epochs = config.training.local_epochs
    clients_per_round = config.clients.per_round

    # Set model for all clients
    for client in clients:
        client.set_model(server.get_global_model())

    best_test_accuracy = 0.0

    # Training loop
    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Round {round_num}/{num_rounds} ---")

        # Select clients for this round
        if config.clients.sampling_strategy == "all":
            selected_clients = clients
        else:  # random sampling
            selected_clients = random.sample(clients, clients_per_round)

        print(f"Selected {len(selected_clients)} clients")

        # Get global weights
        global_weights = server.get_global_weights()

        # Client training
        for client in selected_clients:
            # Receive global model
            client.receive_model(global_weights)

            # Train locally
            weights, num_samples, metrics = client.train_local(
                epochs=local_epochs,
                verbose=config.logging.verbose
            )

            # Send update to server
            server.receive_update(
                client_id=client.client_id,
                weights=weights,
                num_samples=num_samples,
                metrics=metrics
            )

        # Get client metrics BEFORE aggregation (aggregation clears client_updates)
        train_metrics = server.get_client_metrics()

        # Server aggregation
        server.aggregate_weights(
            aggregation_strategy=federated_averaging,
            weighted=config.strategy.fedavg.weighted
        )

        # Evaluate global model
        test_metrics = server.evaluate(verbose=config.logging.verbose)

        # Log metrics
        if round_num % config.logging.log_interval == 0:
            print(f"\n[Round {round_num}]")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Test Loss: {test_metrics['loss']:.4f} | "
                  f"Test Acc: {test_metrics['accuracy']:.2f}%")

            logger.log_round(round_num, train_metrics, test_metrics)

        # Update history
        server.update_history(round_num, train_metrics, test_metrics)

        # Save best model
        if test_metrics["accuracy"] > best_test_accuracy:
            best_test_accuracy = test_metrics["accuracy"]
            if config.logging.save_model:
                logger.save_model(server.get_global_model(), round_num, is_best=True)

        # Update plots
        if config.plotting.enabled and round_num % config.plotting.plot_interval == 0:
            metrics_dict = server.get_history()
            plotter.plot_combined_metrics(
                metrics_dict,
                title=f"{config.experiment.name} - Round {round_num}",
                save_name=f"metrics_round_{round_num}.png"
            )

    print("\n" + "=" * 60)
    print("Federated Learning Completed")
    print("=" * 60)


def run_gossip_learning(gossip_network, clients, logger, plotter):
    """
    Main gossip learning loop

    Args:
        gossip_network: GossipNetwork instance
        clients: List of client instances
        logger: Logger instance
        plotter: Plotter instance
    """
    print("\n" + "=" * 60)
    print("Starting Gossip Learning")
    print("=" * 60)

    num_rounds = config.training.global_rounds
    local_epochs = config.training.local_epochs

    # Get aggregation function
    aggregation_strategy = get_gossip_aggregation(config.gossip.aggregation)

    # Print topology stats
    gossip_network.print_topology_stats()

    # NOTE: Clients already have initial model set in main()
    # This ensures same initialization as centralized mode

    best_test_accuracy = 0.0

    # Gossip learning rounds
    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Round {round_num}/{num_rounds} ---")

        # Run one gossip round
        train_metrics, test_metrics = gossip_network.run_gossip_round(
            round_num=round_num,
            local_epochs=local_epochs,
            aggregation_fn=aggregation_strategy,
            verbose=config.logging.verbose
        )

        # Evaluate per-client accuracy statistics (configurable frequency for performance)
        per_client_eval_interval = getattr(config.logging, 'per_client_eval_interval', 1)
        if round_num % per_client_eval_interval == 0 or round_num == num_rounds:
            client_stats = gossip_network.evaluate_per_client()
        else:
            client_stats = None  # Skip evaluation this round

        # Log metrics
        if round_num % config.logging.log_interval == 0:
            print(f"\n[Round {round_num}]")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Test Loss: {test_metrics['loss']:.4f} | "
                  f"Test Acc: {test_metrics['accuracy']:.2f}%")

            # Print per-client accuracy statistics (if evaluated this round)
            if client_stats is not None:
                print(f"  Client Accuracies: Mean={client_stats['mean']:.2f}%, "
                      f"Std={client_stats['std']:.2f}%, "
                      f"Min={client_stats['min']:.2f}%, "
                      f"Max={client_stats['max']:.2f}%, "
                      f"P90={client_stats['p90']:.2f}%")

            # Print stochastic mode statistics if enabled
            if gossip_network.stochastic_mode:
                if 'trained_clients' in train_metrics:
                    print(f"  Actions: Train={train_metrics['trained_clients']}, "
                          f"Aggregate={train_metrics['aggregated_clients']}, "
                          f"Idle={train_metrics['idle_clients']}")

                # Print energy statistics
                if gossip_network.history["energy_stats"]:
                    energy = gossip_network.history["energy_stats"][-1]
                    print(f"  Energy: Total={energy['total_energy']:.2f}, "
                          f"Avg/Client={energy['avg_energy_per_client']:.2f}")

            logger.log_round(round_num, train_metrics, test_metrics)

        # Update history with per-client statistics
        gossip_network.update_history(round_num, train_metrics, test_metrics, client_stats)

        # Save best model (averaged model)
        if test_metrics["accuracy"] > best_test_accuracy:
            best_test_accuracy = test_metrics["accuracy"]
            if config.logging.save_model:
                # Save averaged model
                averaged_model = copy.deepcopy(clients[0].model)
                averaged_weights = gossip_network._average_client_models()
                averaged_model.load_state_dict(averaged_weights)
                logger.save_model(averaged_model, round_num, is_best=True)

        # Update plots
        if config.plotting.enabled and round_num % config.plotting.plot_interval == 0:
            metrics_dict = gossip_network.get_history()
            plotter.plot_combined_metrics(
                metrics_dict,
                title=f"{config.experiment.name} - Round {round_num}",
                save_name=f"metrics_round_{round_num}.png"
            )

    print("\n" + "=" * 60)
    print("Gossip Learning Completed")
    print("=" * 60)

    # Print energy summary if stochastic mode was used
    if gossip_network.stochastic_mode:
        print("\n" + "=" * 60)
        print("Energy Efficiency Summary")
        print("=" * 60)

        # Get energy statistics for each client
        for i, client in enumerate(clients):
            stats = client.get_energy_stats(
                train_cost=gossip_network.train_energy_cost,
                aggregate_cost=gossip_network.aggregate_energy_cost
            )
            print(f"Client {i}: Train={stats['train_count']}, "
                  f"Aggregate={stats['aggregate_count']}, "
                  f"Idle={stats['idle_count']}, "
                  f"Energy={stats['total_energy']:.2f}")

        # Overall summary
        final_energy = gossip_network._calculate_energy_stats()
        print(f"\nTotal Network Energy: {final_energy['total_energy']:.2f}")
        print(f"Average Energy per Client: {final_energy['avg_energy_per_client']:.2f}")
        print(f"Total Training Operations: {final_energy['total_train_count']}")
        print(f"Total Aggregation Operations: {final_energy['total_aggregate_count']}")
        print(f"Total Idle Operations: {final_energy['total_idle_count']}")
        print("=" * 60)

        # Print straggler analysis
        gossip_network.print_straggler_analysis(percentile_threshold=90.0)


def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("FEDERATED LEARNING SIMULATION")
    print("=" * 80)

    # Set seed for reproducibility
    set_seed(config.experiment.seed)
    print(f"Random seed: {config.experiment.seed}")

    # Get device
    device = get_device()
    print(f"Device: {device}")

    # Prepare data
    client_datasets, test_loader, dataset_info = prepare_data()

    # Create server
    server = create_model_and_server(dataset_info, device, test_loader)

    # Create clients
    clients = create_clients(client_datasets, device)

    # Initialize logger
    logger = FederatedLogger(
        experiment_name=config.experiment.name,
        save_path=config.logging.save_path,
        save_model_path=config.logging.model_save_path,
        config=config.to_dict()
    )

    # Initialize plotter
    plotter = FederatedPlotter(
        save_path=config.plotting.plot_path
    )

    # Check simulation mode
    simulation_mode = config.mode.lower()
    print(f"\nSimulation Mode: {simulation_mode.upper()}")

    if simulation_mode == "centralized":
        # Run centralized federated learning
        run_federated_learning(server, clients, logger, plotter)

        # Save final model
        if config.logging.save_model:
            logger.save_final_model(server.get_global_model())

        # Get metrics for plotting
        metrics = server.get_history()

    elif simulation_mode == "gossip":
        # Set same initial model for all clients (same as centralized mode)
        for client in clients:
            client.set_model(server.get_global_model())

        # Create gossip network
        # Determine neighbors_per_round based on topology
        topology_type = config.gossip.topology
        if topology_type == "random_dynamic":
            neighbors_per_round = config.gossip.random_dynamic.neighbors_per_round
        else:
            neighbors_per_round = config.gossip.random.neighbors_per_round

        # Prepare stochastic parameters if stochastic mode is enabled
        stochastic_mode = config.gossip.sync_mode == "stochastic"
        stochastic_params = None
        if stochastic_mode:
            stochastic_params = {
                'train_prob': config.gossip.stochastic.train_prob,
                'aggregate_prob': config.gossip.stochastic.aggregate_prob,
                'idle_prob': config.gossip.stochastic.idle_prob,
                'initial_train_only_rounds': config.gossip.stochastic.initial_train_only_rounds,
                'train_energy_cost': config.gossip.stochastic.train_energy_cost,
                'aggregate_energy_cost': config.gossip.stochastic.aggregate_energy_cost,
                # Weighted aggregation parameters
                'aggregation_weighting': getattr(config.gossip.stochastic, 'aggregation_weighting', 'equal'),
                'freshness_alpha': getattr(config.gossip.stochastic, 'freshness_alpha', 0.7),
                'staleness_decay': getattr(config.gossip.stochastic, 'staleness_decay', 'linear'),
                # Adaptive probability parameters
                'adaptive_probabilities': getattr(config.gossip.stochastic, 'adaptive_probabilities', False),
                'adaptive_window_size': getattr(config.gossip.stochastic, 'adaptive_window_size', 5),
                'adaptive_improvement_threshold': getattr(config.gossip.stochastic, 'adaptive_improvement_threshold', 0.01),
                'adaptive_learning_probs': getattr(config.gossip.stochastic, 'adaptive_learning_probs', [0.5, 0.2, 0.3]),
                'adaptive_transitioning_probs': getattr(config.gossip.stochastic, 'adaptive_transitioning_probs', [0.3, 0.4, 0.3]),
                'adaptive_converged_probs': getattr(config.gossip.stochastic, 'adaptive_converged_probs', [0.15, 0.55, 0.3])
            }

        gossip_network = GossipNetwork(
            clients=clients,
            topology_type=topology_type,
            sync_mode=config.gossip.sync_mode,
            test_loader=test_loader,
            device=device,
            topology_params={
                'neighbors': config.gossip.ring.neighbors,
                'neighbors_per_round': neighbors_per_round,
                'hub_client_id': config.gossip.star.hub_client_id
            },
            stochastic_mode=stochastic_mode,
            stochastic_params=stochastic_params
        )

        # Run gossip learning
        run_gossip_learning(gossip_network, clients, logger, plotter)

        # Save final model (averaged model)
        if config.logging.save_model:
            final_model = copy.deepcopy(clients[0].model)
            averaged_weights = gossip_network._average_client_models()
            final_model.load_state_dict(averaged_weights)
            logger.save_final_model(final_model)

        # Get metrics for plotting
        metrics = gossip_network.get_history()

    else:
        raise ValueError(f"Unknown mode: {simulation_mode}. Use 'centralized' or 'gossip'")

    # Create final plots
    if config.plotting.enabled:
        print("\nGenerating final plots...")

        plotter.plot_combined_metrics(
            metrics,
            title=f"{config.experiment.name} - Final Results",
            save_name="final_metrics.png"
        )

        plotter.plot_convergence(
            metrics["rounds"],
            metrics["test_accuracy"],
            target_accuracy=90.0,
            save_name="convergence.png"
        )

        # Generate client accuracy distribution plot for gossip mode
        if simulation_mode == "gossip" and len(metrics.get("client_accuracy_mean", [])) > 0:
            # Use client_eval_rounds for x-axis (may be subset of all rounds)
            client_eval_rounds = metrics.get("client_eval_rounds", metrics["rounds"])

            # Filter averaged model accuracy to match evaluation rounds
            round_to_idx = {r: i for i, r in enumerate(metrics["rounds"])}
            filtered_test_accuracy = [
                metrics["test_accuracy"][round_to_idx[r]]
                for r in client_eval_rounds
            ]

            plotter.plot_client_accuracy_distribution(
                rounds=client_eval_rounds,
                averaged_model_accuracy=filtered_test_accuracy,
                client_mean=metrics["client_accuracy_mean"],
                client_min=metrics["client_accuracy_min"],
                client_max=metrics["client_accuracy_max"],
                client_p90=metrics["client_accuracy_p90"],
                client_std=metrics["client_accuracy_std"],
                title=f"{config.experiment.name} - Client Accuracy Distribution",
                save_name="client_accuracy_distribution.png"
            )

    # Finalize logging
    logger.finalize()

    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

# Gossip Protocol for Decentralized Federated Learning

A comprehensive simulation framework for comparing centralized federated learning (FedAvg) with decentralized gossip-based federated learning across multiple network topologies.

**Master's Research Project** | **PyTorch Implementation** | **GPU Accelerated**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [System Architecture](#system-architecture)
- [Algorithms & Flowcharts](#algorithms--flowcharts)
- [Adaptive Probabilities](#adaptive-probabilities-convergence-aware-action-selection)
- [Freshness-Activity Weighting](#freshness-activity-aggregation-weighting)
- [Topologies Explained](#topologies-explained)
- [Configuration Guide](#configuration-guide)
- [Experimental Workflows](#experimental-workflows)
- [Research Applications](#research-applications)

---

## 🎯 Overview

This framework implements and compares two fundamental approaches to federated learning:

### 1. **Centralized Federated Learning (FedAvg)**
Traditional server-client architecture where a central server aggregates client updates.

```
Server ←→ Client 1
      ←→ Client 2
      ←→ Client N
```

### 2. **Gossip Protocol (Decentralized)**
Peer-to-peer architecture where clients exchange models directly with neighbors based on network topology.

```
Client 0 ←→ Client 1 ←→ Client 2
    ↕           ↕           ↕
Client 9 ←→ Client 8 ←→ Client 3
```

### 3. **Stochastic Gossip Protocol (Energy-Efficient)**
Advanced decentralized protocol where each client randomly chooses between train, aggregate, or idle actions each round, optimizing energy efficiency.

```
Round 1:  C0[Train] C1[Train] C2[Idle] C3[Train] ...
Round 2:  C0[Agg]   C1[Idle]  C2[Agg]  C3[Train] ...
          ↓          ↓         ↓        ↓
        Energy tracking: Train=100, Aggregate=5, Idle=0
```

### Key Research Questions Addressed

- ✅ How does topology affect convergence speed?
- ✅ What's the communication-accuracy trade-off?
- ✅ How robust are different topologies to Non-IID data?
- ✅ Can dynamic topologies improve robustness?
- ✅ Is decentralized FL viable for real-world P2P networks?

---

## ✨ Features

### Simulation Modes

| Mode | Architecture | Aggregation | Energy Tracking | Use Case |
|------|--------------|-------------|-----------------|----------|
| **Centralized** | Server-Client | Server-side FedAvg | ❌ No | Baseline comparison |
| **Gossip (Sync)** | Peer-to-Peer | Client-side FedAvg | ❌ No | Realistic P2P scenarios |
| **Gossip (Stochastic)** | Peer-to-Peer | Selective FedAvg | ✅ **Yes** | Energy-efficient FL research |

### Network Topologies

| Topology | Connections/Client | Messages/Round | Convergence | Scalability | Realism |
|----------|-------------------|----------------|-------------|-------------|---------|
| **Fully-Connected** | N-1 | N×(N-1) | ⚡ Fastest | ❌ O(N²) | ❌ Unrealistic |
| **Ring** | 2×K | N×2K | 🐌 Slow | ✅ O(N) | ✅ Good |
| **Random** | K (fixed) | N×K | 🏃 Medium | ✅ O(N) | 🟡 Moderate |
| **Random-Dynamic** | K (changes) | N×K | 🏃 Medium | ✅ O(N) | ✅ Very Realistic |
| **Star** | Hub:N-1, Others:1 | 2(N-1) | Hub:⚡, Others:🐌 | 🟡 Bottleneck | 🟡 Hierarchical |

### Datasets & Partitioning

- **Datasets**: MNIST, Fashion-MNIST, CIFAR-10
- **IID**: Uniform random distribution
- **Non-IID**: Class-based, Dirichlet distribution

### Models

- **SimpleCNN**: For MNIST/Fashion-MNIST (1.6M parameters)
- **CIFAR10_CNN**: Optimized for CIFAR-10
- **ResNet**: ResNet-18/34/50 variants

---

## 📁 Project Structure

```
Gossip-Federated-Learning/
│
├── 📄 config.yaml                     # Main configuration file
├── 📄 config_loader.py                # YAML loader with dot-notation access
├── 📄 main.py                         # Main orchestrator (entry point)
├── 📄 README.md                       # This file
│
├── 📂 data/                           # Data handling
│   ├── dataset_loader.py              # Load MNIST, F-MNIST, CIFAR-10
│   └── utils.py                       # IID/Non-IID partitioning logic
│
├── 📂 models/                         # Neural network architectures
│   └── model.py                       # SimpleCNN, CIFAR10_CNN, ResNet
│
├── 📂 federated_network/              # Core federated learning components
│   ├── server.py                      # Centralized server (FedAvg aggregation)
│   ├── client.py                      # Client-side training
│   └── gossip_network.py              # Gossip protocol & topology manager
│
├── 📂 strategy/                       # Aggregation strategies
│   ├── fedavg/
│   │   └── fedavg.py                  # Federated Averaging implementation
│   └── gossip_aggregation.py         # Gossip-specific aggregations
│
├── 📂 logs/                           # Experiment logs
│   ├── logging.py                     # Logger implementation
│   ├── results/                       # JSON/CSV metrics
│   └── models/                        # Saved model checkpoints
│
└── 📂 plots/                          # Visualization
    ├── plot.py                        # Plotting utilities
    └── results/                       # Generated plots (PNG)
```

---

## 🚀 Installation

### Requirements

```
Python >= 3.8
PyTorch >= 1.10
torchvision
numpy
PyYAML
matplotlib
```

### Setup

```bash
# Clone repository
git clone <repository-url>
cd Gossip-Federated-Learning

# Install dependencies
pip install torch torchvision numpy pyyaml matplotlib

# Verify installation
python main.py
```

---

## ⚡ Quick Start

### 1. Run Centralized FedAvg (Baseline)

```bash
# Edit config.yaml
mode: "centralized"

# Run
python main.py

# Results in: logs/results/fedavg_baseline_YYYYMMDD_HHMMSS/
```

### 2. Run Gossip (Fully-Connected) - Should Match Centralized

```bash
# Edit config.yaml
mode: "gossip"
gossip:
  topology: "fully_connected"

# Run
python main.py
```

**Expected**: ~97.5% test accuracy (same as centralized)

### 3. Run Gossip (Ring) - Realistic P2P

```bash
# Edit config.yaml
mode: "gossip"
gossip:
  topology: "ring"
  ring:
    neighbors: 2

# Run
python main.py
```

**Expected**: Slower convergence, needs more rounds

### 4. Run Gossip (Random Dynamic) - Most Realistic

```bash
# Edit config.yaml
mode: "gossip"
gossip:
  topology: "random_dynamic"
  random_dynamic:
    neighbors_per_round: 3

# Run
python main.py
```

**Expected**: Neighbors change every round, more robust

### 5. Run Stochastic Gossip - Energy-Efficient

```bash
# Edit config.yaml
mode: "gossip"
gossip:
  topology: "random_dynamic"
  sync_mode: "stochastic"
  stochastic:
    train_prob: 0.4
    aggregate_prob: 0.3
    idle_prob: 0.3
    initial_train_only_rounds: 3

# Run
python main.py
```

**Expected**: Energy tracking enabled, clients randomly train/aggregate/idle each round

**Output includes:**
```
Actions: Train=4, Aggregate=3, Idle=3
Energy: Total=415.00, Avg/Client=41.50

Energy Efficiency Summary:
Client 0: Train=22, Aggregate=15, Idle=13, Energy=2275.00
Total Network Energy: 20750.00
```

---

## 🏗️ System Architecture

### High-Level System Flow

```mermaid
graph TB
    Start([Start]) --> Config[Load config.yaml]
    Config --> Seed[Set Random Seed]
    Seed --> Data[Load Dataset<br/>MNIST/F-MNIST/CIFAR-10]
    Data --> Partition{Data<br/>Partitioning}

    Partition -->|IID| IID[Uniform Random Split]
    Partition -->|Non-IID| NonIID[Class-based or Dirichlet]

    IID --> Model
    NonIID --> Model

    Model[Create Model<br/>CNN/ResNet] --> Server[Initialize Server<br/>with Global Model]
    Server --> Clients[Create Clients<br/>with Local Data]

    Clients --> Mode{Simulation<br/>Mode?}

    Mode -->|Centralized| CentralLoop[Centralized Loop]
    Mode -->|Gossip| GossipLoop[Gossip Loop]

    CentralLoop --> Log[Logging & Plots]
    GossipLoop --> Log

    Log --> End([End])
```

### Centralized Mode Architecture

```mermaid
sequenceDiagram
    participant S as Server
    participant C1 as Client 1
    participant C2 as Client 2
    participant CN as Client N

    Note over S: Initialize Global Model

    loop For Each Round (1 to R)
        S->>C1: Send global_weights
        S->>C2: Send global_weights
        S->>CN: Send global_weights

        Note over C1,CN: All clients train locally<br/>on private data

        C1->>S: Send local_weights_1 (6000 samples)
        C2->>S: Send local_weights_2 (6000 samples)
        CN->>S: Send local_weights_N (6000 samples)

        Note over S: FedAvg Aggregation<br/>weighted by num_samples

        Note over S: Evaluate on test set<br/>Report accuracy
    end
```

### Gossip Mode Architecture (Ring Example)

```mermaid
sequenceDiagram
    participant C0 as Client 0
    participant C1 as Client 1
    participant C2 as Client 2
    participant C3 as Client 3
    participant C4 as Client 4

    Note over C0,C4: All start with same initial model

    loop For Each Round (1 to R)
        Note over C0,C4: PHASE 1: Train locally<br/>(independent, parallel)

        Note over C0,C4: PHASE 2: Snapshot all models

        par Client 0 Aggregates
            C4->>C0: model_4
            C1->>C0: model_1
            Note over C0: Avg(model_0, model_4, model_1)
        and Client 1 Aggregates
            C0->>C1: model_0
            C2->>C1: model_2
            Note over C1: Avg(model_1, model_0, model_2)
        and Client 2 Aggregates
            C1->>C2: model_1
            C3->>C2: model_3
            Note over C2: Avg(model_2, model_1, model_3)
        and Client 3 Aggregates
            C2->>C3: model_2
            C4->>C3: model_4
            Note over C3: Avg(model_3, model_2, model_4)
        and Client 4 Aggregates
            C3->>C4: model_3
            C0->>C4: model_0
            Note over C4: Avg(model_4, model_3, model_0)
        end

        Note over C0,C4: PHASE 3: Evaluate<br/>Avg(all client models)
    end
```

---

## 📊 Algorithms & Flowcharts

### Algorithm 1: Centralized FedAvg

```mermaid
flowchart TD
    Start([Start Round t]) --> Init[Server: global_model_t]
    Init --> Broadcast[Server sends global_model_t<br/>to ALL clients]

    Broadcast --> TrainStart{For each client i}
    TrainStart --> Train[Client i trains on local data<br/>for E epochs]
    Train --> Return[Client i returns:<br/>- trained_weights_i<br/>- num_samples_i]
    Return --> TrainEnd{All clients done?}
    TrainEnd -->|No| TrainStart
    TrainEnd -->|Yes| Aggregate

    Aggregate[Server: FedAvg Aggregation<br/>global_model_t+1 = Σ n_i/N × weights_i]

    Aggregate --> Evaluate[Server evaluates<br/>global_model_t+1 on test set]
    Evaluate --> Log[Log metrics:<br/>- Train accuracy<br/>- Test accuracy<br/>- Round number]

    Log --> Check{Round < R?}
    Check -->|Yes| Init
    Check -->|No| End([End])
```

---

### Algorithm 2: Gossip Protocol

```mermaid
flowchart TD
    Start([Start Round t]) --> TopoCheck{Topology<br/>Type?}

    TopoCheck -->|random_dynamic| Rebuild[Rebuild Topology<br/>Select new random neighbors]
    TopoCheck -->|Other| Skip[Use existing topology]

    Rebuild --> Phase1
    Skip --> Phase1

    Phase1[PHASE 1: Local Training]
    Phase1 --> TrainLoop{For each client i}

    TrainLoop --> LocalTrain[Client i trains on<br/>own model with local data]
    LocalTrain --> TrainDone{All clients done?}
    TrainDone -->|No| TrainLoop
    TrainDone -->|Yes| Phase2

    Phase2[PHASE 2: Snapshot All Models]
    Phase2 --> Snapshot[snapshot = copy all client models<br/>CRITICAL: Freeze state before aggregation]

    Snapshot --> Phase3[PHASE 3: Peer Aggregation]
    Phase3 --> AggLoop{For each client i}

    AggLoop --> GetNeighbors[Get neighbor_ids from topology i]
    GetNeighbors --> Collect[Collect models:<br/>- snapshot i own<br/>- snapshot neighbors]
    Collect --> LocalAgg[Client i: FedAvg aggregation<br/>of own + neighbor models]
    LocalAgg --> UpdateModel[Update client i model]
    UpdateModel --> AggDone{All clients done?}

    AggDone -->|No| AggLoop
    AggDone -->|Yes| Eval

    Eval[PHASE 4: Evaluation<br/>Average ALL client models]
    Eval --> TestEval[Evaluate averaged model<br/>on test set]
    TestEval --> Log[Log metrics]

    Log --> Check{Round < R?}
    Check -->|Yes| TopoCheck
    Check -->|No| End([End])
```

---

### Algorithm 3: Stochastic Gossip Protocol (Energy-Efficient)

```mermaid
flowchart TD
    Start([Start Round t]) --> TopoCheck{Topology<br/>Type?}

    TopoCheck -->|random_dynamic| Rebuild[Rebuild Topology<br/>Select new random neighbors]
    TopoCheck -->|Other| Skip[Use existing topology]

    Rebuild --> Phase1
    Skip --> Phase1

    Phase1[PHASE 1: Stochastic Action Selection]
    Phase1 --> RoundCheck{Round ≤<br/>initial_rounds?}

    RoundCheck -->|Yes| InitialActions[Each client chooses:<br/>TRAIN or IDLE only<br/>No aggregation yet]
    RoundCheck -->|No| LaterActions[Each client chooses:<br/>TRAIN, AGGREGATE, or IDLE]

    InitialActions --> ActionLoop
    LaterActions --> ActionLoop

    ActionLoop{For each client i}
    ActionLoop --> HasTrained{Client has<br/>trained before?}

    HasTrained -->|No| TrainOrIdle[Choose: TRAIN or IDLE<br/>Normalize probabilities]
    HasTrained -->|Yes| AllActions[Choose: TRAIN, AGGREGATE, or IDLE<br/>Use configured probabilities]

    TrainOrIdle --> StoreAction
    AllActions --> StoreAction

    StoreAction[Store action_i for client i]
    StoreAction --> ActionDone{All clients done?}

    ActionDone -->|No| ActionLoop
    ActionDone -->|Yes| Phase2

    Phase2[PHASE 2: Execute Training]
    Phase2 --> TrainLoop{For each client i}

    TrainLoop --> CheckAction{action_i == TRAIN?}
    CheckAction -->|Yes| LocalTrain[Train local model<br/>Increment train_count<br/>Set has_trained_model = True]
    CheckAction -->|No, IDLE| IncrIdle[Increment idle_count<br/>Do nothing]
    CheckAction -->|No, AGGREGATE| SkipTrain[Skip training phase]

    LocalTrain --> TrainNext
    IncrIdle --> TrainNext
    SkipTrain --> TrainNext

    TrainNext{All clients done?}
    TrainNext -->|No| TrainLoop
    TrainNext -->|Yes| Phase3

    Phase3[PHASE 3: Snapshot Models]
    Phase3 --> Snapshot[Create snapshot of all<br/>trained client models<br/>CRITICAL: Freeze state]

    Snapshot --> Phase4[PHASE 4: Execute Aggregation]
    Phase4 --> AggLoop{For each client i}

    AggLoop --> CheckAgg{action_i == AGGREGATE<br/>AND has_trained_model?}

    CheckAgg -->|Yes| GetNeighbors[Get neighbor_ids from topology_i]
    CheckAgg -->|No| SkipAgg[Skip aggregation]

    GetNeighbors --> Collect[Collect models from snapshot:<br/>- Own model if has_trained_model<br/>- Neighbor models if they trained]
    Collect --> CountModels{len peer_updates >= 2?}

    CountModels -->|Yes| LocalAgg[FedAvg aggregation<br/>Update client model<br/>Increment aggregate_count]
    CountModels -->|No| SkipAgg

    LocalAgg --> AggNext
    SkipAgg --> AggNext

    AggNext{All clients done?}
    AggNext -->|No| AggLoop
    AggNext -->|Yes| Phase5

    Phase5[PHASE 5: Calculate Metrics]
    Phase5 --> CalcTrain[Calculate training metrics<br/>weighted average]
    CalcTrain --> Eval[Evaluate averaged model<br/>on test set]

    Eval --> Phase6[PHASE 6: Energy Tracking]
    Phase6 --> CalcEnergy[For each client:<br/>train_energy = train_count × 100<br/>agg_energy = aggregate_count × 5<br/>total_energy = train + agg]

    CalcEnergy --> SumEnergy[Sum total energy across clients<br/>Calculate avg energy per client]
    SumEnergy --> LogAll[Log all metrics:<br/>- Train/Test loss/accuracy<br/>- Action counts<br/>- Energy statistics]

    LogAll --> Check{Round < R?}
    Check -->|Yes| TopoCheck
    Check -->|No| EnergySummary[Print Energy Efficiency Summary:<br/>Per-client breakdown<br/>Network totals]

    EnergySummary --> End([End])
```

#### Key Design Decisions

**1. Three-State Action Model**
- **TRAIN**: Full local training (expensive, 100 energy units)
- **AGGREGATE**: Share knowledge with neighbors (cheap, 5 energy units)
- **IDLE**: Do nothing (free, 0 energy units)

**2. Initial Training Constraint**
- First `initial_train_only_rounds` (default: 3): Only TRAIN or IDLE
- Prevents aggregation before any models exist
- Ensures network has trained models before gossip begins

**3. Aggregation Safety**
- Client can only aggregate if `has_trained_model == True`
- Only include neighbor models that have trained
- Require at least 2 models (own + 1 neighbor) for aggregation

**4. Snapshot Mechanism**
- Freeze all model states before aggregation phase
- Prevents cascading updates during peer aggregation
- Ensures consistency: all aggregations use same snapshot

**5. Energy Cost Model**
- Training: 100 units (20× more expensive than aggregation)
- Aggregation: 5 units (cheap communication cost)
- Idle: 0 units (no operation)
- Realistic ratio: Training involves full backpropagation, aggregation is just averaging

**6. Probability Configuration**
- Default: 40% train, 30% aggregate, 30% idle
- Probabilities normalized when subset of actions available
- Configurable via config.yaml for experiments

**7. Energy Tracking**
- Per-client counters: train_count, aggregate_count, idle_count
- Real-time energy calculation each round
- Final summary with per-client and network-wide statistics

#### Why Stochastic Gossip?

**Problem with Traditional Gossip:**
- All clients train every round → high energy consumption
- Inefficient for resource-constrained devices (mobile, IoT)
- Unnecessary when knowledge can be spread through aggregation

**Stochastic Gossip Solution:**
- Only ~40% of clients train each round → 60% energy savings on training
- Aggregation (cheap) spreads knowledge without expensive training
- Idle clients save 100% energy that round
- Models still converge through gossip diffusion

**Research Applications:**
- Energy-efficient federated learning
- Mobile and IoT deployments
- Battery-constrained devices
- Cost-optimized federated learning
- Asynchronous participation patterns

---

### Adaptive Probabilities (Convergence-Aware Action Selection)

When enabled, each client independently monitors its own training loss history using a sliding window and dynamically switches its action probabilities based on its detected convergence phase.

#### Convergence Phases

```mermaid
stateDiagram-v2
    [*] --> Learning
    Learning --> Transitioning : Loss improvement slows
    Transitioning --> Converged : Loss plateaus
    Converged --> Learning : Loss improves again
    Transitioning --> Learning : Loss improves fast again
```

| Phase | Condition | Train | Aggregate | Idle | Behavior |
|---|---|---|---|---|---|
| **Learning** | Relative improvement > 2× threshold | 50% | 20% | 30% | Model actively learning — favor training |
| **Transitioning** | Improvement between 1–2× threshold | 30% | 40% | 30% | Balanced — spread knowledge via aggregation |
| **Converged** | Improvement < threshold | 15% | 55% | 30% | Plateau — favor cheap aggregation over training |

#### How It Works

1. Client maintains a loss history window (default: 5 rounds)
2. Each round: computes relative improvement = `(first_loss - last_loss) / first_loss`
3. Classifies phase and uses the corresponding probability set

#### Configuration

```yaml
gossip:
  stochastic:
    adaptive_probabilities: false           # Enable convergence-aware probabilities
    adaptive_window_size: 5                 # Sliding window size for loss history
    adaptive_improvement_threshold: 0.01    # Threshold for convergence detection
    adaptive_learning_probs: [0.5, 0.2, 0.3]
    adaptive_transitioning_probs: [0.3, 0.4, 0.3]
    adaptive_converged_probs: [0.15, 0.55, 0.3]
```

> **Note:** When disabled (`adaptive_probabilities: false`), all clients use the fixed `train_prob`, `aggregate_prob`, `idle_prob` for all rounds.

---

### Freshness-Activity Aggregation Weighting

By default, all peer models contribute equally during aggregation (`aggregation_weighting: "equal"`). When set to `"freshness_activity"`, peer contributions are weighted by how recently and how much they have trained.

#### Weight Formula

```
weight_i = alpha × freshness_i + (1 - alpha) × experience_i
```

- **Freshness** (controlled by `freshness_alpha`): Decay based on rounds since the peer last trained
  - Linear: `freshness = 1 / (1 + staleness)`
  - Exponential: `freshness = decay_rate ^ staleness`
- **Experience** (`1 - freshness_alpha` weight): Normalized cumulative training count of the peer

| Mode | When to Use | Effect |
|---|---|---|
| `equal` (default) | General use | All peers contribute equally — simple and unbiased |
| `freshness_activity` | Staleness matters | Recent, experienced peers weighted higher |

#### Configuration

```yaml
gossip:
  aggregation_weighting: "equal"   # or "freshness_activity"
  freshness_alpha: 0.7             # 70% freshness, 30% experience
  staleness_decay: "linear"        # or "exponential"
```

---

## 🌐 Topologies Explained

### Visual Comparison

```
Fully-Connected (N=5):       Ring (N=5, K=1):        Random (N=5, K=2):
    0 ─── 1                      0 ─── 1                 0 ─── 2
    │ ╲ ╱ │                      │     │                 │     │
    │  ╳  │                      4     2                 1 ─── 4
    │ ╱ ╲ │                      │     │                       │
    3 ─── 2                      3 ─── 2                       3
    │ ╲ ╱ │                                           (Random connections)
    └──4──┘
  (All connected)             (Circular ring)

Star (N=5, hub=0):          Random-Dynamic (N=5, K=2):
       1                     Round 1:      Round 2:
       │                     0 ─── 2       0 ─── 1
       0 (hub)               │     │       │     │
     ╱ │ ╲                   1 ─── 4       2 ─── 4
    2  3  4                        │             │
                                   3             3
  (Hub connects all)         (Changes each round!)
```

### Topology Comparison Table

| Topology | Connections | Messages/Round | Convergence | Communication Cost | Scalability | Realism | Use Case |
|----------|-------------|----------------|-------------|-------------------|-------------|---------|----------|
| **Fully-Connected** | N-1 per client | N×(N-1) ≈ 90 | ⚡ Round 5: 97.56% | Very High (O(N²)) | ❌ Poor | ❌ Unrealistic | Baseline comparison |
| **Ring (K=2)** | 4 per client | N×4 = 40 | 🐌 Round 10+: 97% | Low (O(N)) | ✅ Excellent | ✅ Good | Large-scale P2P |
| **Random (K=3)** | 3 per client | N×3 = 30 | 🏃 Round 7-8: 97% | Low (O(N)) | ✅ Good | 🟡 Moderate | Balanced trade-off |
| **Random-Dynamic (K=3)** | 3 per client (changes) | N×3 = 30 | 🏃 Round 7-9: 97% | Low (O(N)) | ✅ Good | ✅ **Best** | Dynamic networks |
| **Star (hub=0)** | Hub: 9, Others: 1 | 2×9 = 18 | Hub: ⚡<br/>Others: 🐌 | Very Low (O(N)) | 🟡 Bottleneck | 🟡 Hierarchical | Edge computing |

### When to Use Each Topology

#### Fully-Connected
✅ **Use when:**
- Comparing with centralized baseline (should be identical)
- Small number of clients (<20)
- Need fastest convergence

❌ **Don't use when:**
- Simulating realistic P2P networks
- Large number of clients (100+)
- Communication cost matters

#### Ring
✅ **Use when:**
- Simulating large-scale P2P networks
- Communication bandwidth is limited
- Studying locality effects in FL
- Need predictable communication patterns

❌ **Don't use when:**
- Need fast convergence
- Clients are geographically close
- Time is more important than bandwidth

#### Random (Fixed)
✅ **Use when:**
- Need reproducible experiments
- Balanced communication-convergence trade-off
- Studying random graph properties
- Moderate-scale P2P (10-100 clients)

❌ **Don't use when:**
- Need to simulate dynamic networks
- Want to study topology changes

#### Random-Dynamic
✅ **Use when:**
- Simulating realistic P2P networks (clients join/leave)
- Mobile/wireless networks
- Testing robustness to topology changes
- Preventing information bottlenecks
- Most realistic research scenarios

❌ **Don't use when:**
- Need reproducible results (use fixed random instead)
- Need deterministic behavior

#### Star
✅ **Use when:**
- Hierarchical architectures (edge server + devices)
- One powerful hub, weak periphery
- Studying single-point-of-failure
- Minimal total communication

❌ **Don't use when:**
- Need fairness (all clients converge equally)
- Hub failure is catastrophic
- Truly decentralized architecture needed

---

## ⚙️ Configuration Guide

### Complete Configuration Example

```yaml
# ========================================
# SIMULATION MODE
# ========================================
mode: "gossip"  # Options: "centralized" or "gossip"

# ========================================
# CLIENT CONFIGURATION
# ========================================
clients:
  total: 10                    # Total number of clients
  per_round: 10                # Clients participating per round (≤ total)
  sampling_strategy: "all"     # "all" or "random"

# ========================================
# TRAINING CONFIGURATION
# ========================================
training:
  local_epochs: 5              # Epochs each client trains per round
  global_rounds: 50            # Total communication rounds
  batch_size: 64               # Mini-batch size
  learning_rate: 0.01          # Learning rate
  optimizer: "SGD"             # "SGD" or "Adam"
  momentum: 0.9                # SGD momentum
  weight_decay: 0.0001         # L2 regularization

# ========================================
# DATA CONFIGURATION
# ========================================
data:
  dataset: "MNIST"             # "MNIST", "F-MNIST", or "CIFAR-10"
  data_path: "./data/datasets"
  iid: true                    # true = IID, false = Non-IID

  # Non-IID settings (used only if iid: false)
  non_iid:
    strategy: "class_based"    # "class_based" or "dirichlet"
    classes_per_client: 2      # For class_based
    alpha: 0.5                 # For dirichlet (lower = more heterogeneous)
    min_samples: 10            # Minimum samples per client

# ========================================
# MODEL CONFIGURATION
# ========================================
model:
  architecture: "CNN"          # "CNN" or "ResNet"

  # CNN settings
  cnn:
    conv_channels: [32, 64]
    fc_hidden: 512
    dropout: 0.5

  # ResNet settings
  resnet:
    depth: 18                  # 18, 34, or 50
    pretrained: false

# ========================================
# STRATEGY CONFIGURATION
# ========================================
strategy:
  name: "FedAvg"
  fedavg:
    weighted: true             # Weight by num_samples

# ========================================
# GOSSIP PROTOCOL CONFIGURATION
# (used only when mode: "gossip")
# ========================================
gossip:
  topology: "random_dynamic"   # Topology type
  sync_mode: "sync"            # "sync", "async", or "stochastic"
  aggregation: "FedAvg"        # Aggregation strategy

  # Topology-specific settings
  fully_connected:
    # No parameters needed

  ring:
    neighbors: 2               # Neighbors on each side

  random:
    neighbors_per_round: 3     # Fixed neighbors

  random_dynamic:
    neighbors_per_round: 3     # Dynamic neighbors (changes each round)

  star:
    hub_client_id: 0           # Hub client index

  # Stochastic gossip settings (used when sync_mode: "stochastic")
  stochastic:
    train_prob: 0.4            # Probability of training action (0.0-1.0)
    aggregate_prob: 0.3        # Probability of aggregation action (0.0-1.0)
    idle_prob: 0.3             # Probability of idle action (0.0-1.0)
                               # Note: train_prob + aggregate_prob + idle_prob should = 1.0
    initial_train_only_rounds: 3  # First N rounds: only train or idle (no aggregate)
    train_energy_cost: 100.0   # Energy cost per training operation
    aggregate_energy_cost: 5.0 # Energy cost per aggregation operation
                               # Typical ratio: training is 20x more expensive

  # Evaluation settings
  evaluation:
    method: "average_all"      # "average_all", "best_client", "all_clients"
    eval_interval: 1           # Evaluate every N rounds

# ========================================
# LOGGING CONFIGURATION
# ========================================
logging:
  log_interval: 1
  save_path: "./logs/results"
  save_model: true
  model_save_path: "./logs/models"
  verbose: true

# ========================================
# PLOTTING CONFIGURATION
# ========================================
plotting:
  enabled: true
  save_plots: true
  plot_path: "./plots/results"
  metrics:
    - "accuracy"
    - "loss"
    - "convergence"
  plot_interval: 5

# ========================================
# EXPERIMENT CONFIGURATION
# ========================================
experiment:
  name: "fedavg_baseline"
  seed: 42                     # Random seed for reproducibility
  device: "auto"               # "auto", "cpu", "cuda", or "mps"
```

---

## 🧪 Experimental Workflows

### Workflow 1: Centralized vs Gossip Comparison

```mermaid
flowchart LR
    Start([Start Experiment]) --> Config1[Config: mode=centralized]
    Config1 --> Run1[python main.py]
    Run1 --> Results1[Save: centralized_results.json]

    Results1 --> Config2[Config: mode=gossip, topology=fully_connected]
    Config2 --> Run2[python main.py]
    Run2 --> Results2[Save: gossip_fully_results.json]

    Results2 --> Compare[Compare Results:<br/>Should be nearly identical]
    Compare --> End([End])
```

### Workflow 2: Topology Comparison

```mermaid
flowchart TD
    Start([Start Topology Study]) --> BaseConfig[Base Config:<br/>mode=gossip<br/>dataset=MNIST<br/>rounds=50]

    BaseConfig --> Topo1[Run 1: fully_connected]
    BaseConfig --> Topo2[Run 2: ring neighbors=2]
    BaseConfig --> Topo3[Run 3: random neighbors=3]
    BaseConfig --> Topo4[Run 4: random_dynamic neighbors=3]
    BaseConfig --> Topo5[Run 5: star hub=0]

    Topo1 --> Collect[Collect All Results]
    Topo2 --> Collect
    Topo3 --> Collect
    Topo4 --> Collect
    Topo5 --> Collect

    Collect --> Analysis[Analysis:<br/>- Convergence speed<br/>- Communication cost<br/>- Final accuracy]
    Analysis --> Plots[Generate Comparison Plots]
    Plots --> End([End])
```

### Workflow 3: IID vs Non-IID Study

```bash
# Run 1: IID data, centralized
config.yaml:
  mode: "centralized"
  data.iid: true

python main.py
# Save results as centralized_iid.json

# Run 2: Non-IID data, centralized
config.yaml:
  mode: "centralized"
  data.iid: false
  data.non_iid.strategy: "class_based"
  data.non_iid.classes_per_client: 2

python main.py
# Save results as centralized_noniid.json

# Run 3: IID data, gossip ring
config.yaml:
  mode: "gossip"
  gossip.topology: "ring"
  data.iid: true

python main.py
# Save results as gossip_ring_iid.json

# Run 4: Non-IID data, gossip ring
config.yaml:
  mode: "gossip"
  gossip.topology: "ring"
  data.iid: false

python main.py
# Save results as gossip_ring_noniid.json

# Compare: How does Non-IID affect different topologies?
```

### Workflow 4: Energy Efficiency Study (Stochastic Gossip)

```bash
# Experiment: Compare energy consumption across different configurations

# Run 1: Traditional gossip (baseline)
config.yaml:
  mode: "gossip"
  gossip.topology: "random_dynamic"
  gossip.sync_mode: "sync"

python main.py
# Track: Total training operations = 10 clients × 50 rounds = 500
# Energy: 500 × 100 = 50,000 units

# Run 2: Stochastic gossip (40% train, 30% agg, 30% idle)
config.yaml:
  mode: "gossip"
  gossip.topology: "random_dynamic"
  gossip.sync_mode: "stochastic"
  gossip.stochastic:
    train_prob: 0.4
    aggregate_prob: 0.3
    idle_prob: 0.3

python main.py
# Expected: ~200 training ops, ~150 agg ops, ~150 idle ops
# Energy: (200 × 100) + (150 × 5) = 20,750 units
# Savings: 58.5% energy reduction

# Run 3: Very energy-efficient (20% train, 50% agg, 30% idle)
config.yaml:
  gossip.stochastic:
    train_prob: 0.2
    aggregate_prob: 0.5
    idle_prob: 0.3

python main.py
# Expected: ~100 training ops, ~250 agg ops
# Energy: (100 × 100) + (250 × 5) = 11,250 units
# Savings: 77.5% energy reduction
# Question: Does accuracy degrade significantly?

# Run 4: Aggressive training (60% train, 20% agg, 20% idle)
config.yaml:
  gossip.stochastic:
    train_prob: 0.6
    aggregate_prob: 0.2
    idle_prob: 0.2

python main.py
# Expected: ~300 training ops
# Energy: Higher than Run 2
# Question: Does faster convergence offset higher energy cost?

# Analysis:
# - Plot: Energy consumption vs Test accuracy
# - Plot: Convergence speed (rounds to 95% acc) vs Total energy
# - Find: Optimal probability distribution for your use case
```

### Workflow 5: Stochastic Gossip with Different Topologies

```bash
# Experiment: How does topology affect energy efficiency in stochastic mode?

# All runs use stochastic gossip with same probabilities
config.yaml:
  mode: "gossip"
  gossip.sync_mode: "stochastic"
  gossip.stochastic:
    train_prob: 0.4
    aggregate_prob: 0.3
    idle_prob: 0.3

# Run 1: Fully-connected
config.yaml:
  gossip.topology: "fully_connected"

python main.py
# Each aggregate operation includes all client models
# Maximum knowledge sharing per aggregation

# Run 2: Ring (neighbors=2)
config.yaml:
  gossip.topology: "ring"
  gossip.ring.neighbors: 2

python main.py
# Each aggregate operation includes 4 neighbors
# Slower knowledge propagation

# Run 3: Random-dynamic (neighbors=3)
config.yaml:
  gossip.topology: "random_dynamic"
  gossip.random_dynamic.neighbors_per_round: 3

python main.py
# Each aggregate operation includes 3 neighbors
# Balanced approach

# Compare:
# - Same energy consumption (same action probabilities)
# - Different convergence speeds
# - Which topology gives best accuracy for same energy budget?
```

---

---

## 🔬 Research Applications

### Research Questions You Can Answer

1. **Communication Efficiency**
   - How does topology affect total communication cost?
   - What's the optimal neighbors_per_round for random topology?
   - At what point does ring outperform fully-connected?

2. **Convergence Analysis**
   - How many extra rounds does ring need vs fully-connected?
   - Does random-dynamic improve convergence variance?
   - How does Non-IID data affect different topologies?

3. **Robustness**
   - Which topology is most robust to heterogeneous data?
   - How does dynamic topology handle client dropout?
   - Does gossip reduce client drift in Non-IID scenarios?

4. **Scalability**
   - How does performance scale with 10, 50, 100 clients?
   - Which topology is most scalable?
   - Communication cost vs accuracy trade-offs

5. **Practical Deployment**
   - Is gossip protocol viable for real P2P networks?
   - What topology works best for mobile networks?
   - How to balance privacy, efficiency, and accuracy?

6. **Energy Efficiency (Stochastic Gossip)**
   - How much energy can be saved vs traditional gossip?
   - What's the optimal probability distribution (train/aggregate/idle)?
   - Does convergence speed degrade with lower training probability?
   - Can we maintain accuracy with 30% training, 70% aggregate/idle?
   - How does energy consumption scale with number of clients?
   - What's the trade-off between energy and convergence rounds?
   - Does stochastic gossip work well with Non-IID data?
   - How does topology affect energy efficiency in stochastic mode?
   - Can adaptive probabilities improve energy-accuracy trade-off?
   - Is stochastic gossip viable for battery-constrained devices?

---

## 📊 Output Files

### Directory Structure After Experiment

```
Gossip-Federated-Learning/
├── logs/
│   ├── results/
│   │   └── fedavg_baseline_20241127_025230/
│   │       ├── metrics.json         # All metrics
│   │       ├── metrics.csv          # For analysis
│   │       └── config.json          # Experiment config snapshot
│   └── models/
│       └── fedavg_baseline_20241127_025230/
│           ├── model_final.pt       # Final model
│           └── model_best.pt        # Best model (highest test acc)
└── plots/
    └── results/
        ├── final_metrics.png        # Accuracy & loss curves
        ├── convergence.png          # Convergence analysis
        └── metrics_round_5.png      # Intermediate plots
```

### metrics.json Format

```json
{
  "rounds": [1, 2, 3, 4, 5],
  "train_loss": [1.4275, 0.3544, 0.2175, 0.1623, 0.1365],
  "train_accuracy": [53.27, 88.95, 93.28, 94.97, 95.74],
  "test_loss": [0.3610, 0.1773, 0.1158, 0.0903, 0.0762],
  "test_accuracy": [90.20, 94.67, 96.34, 97.14, 97.57]
}
```

---

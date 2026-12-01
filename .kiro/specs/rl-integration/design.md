# Design Document: Reinforcement Learning Integration for Parkinson's Disease EEG Classification

## Overview

This document specifies the technical design for integrating Reinforcement Learning (RL) capabilities into an existing supervised learning pipeline for Parkinson's Disease (PD) EEG signal classification. The design introduces three RL algorithms—Deep Q-Network (DQN), Proximal Policy Optimization (PPO), and Asynchronous Advantage Actor-Critic (A3C)—as alternative learning strategies to the current supervised baseline models (Gradient Boosting, SVM, Logistic Regression, Ridge Classifier).

### Research Context

This is a **Proof of Concept (PoC)** phase for PhD-level research exploring whether RL-based adaptive learning can match or exceed supervised learning performance on biomedical signal classification tasks. The integration maintains strict backward compatibility, ensuring the existing pipeline remains functional while adding optional RL capabilities for experimental comparison.

### Design Philosophy

1. **Modularity**: RL components are self-contained modules that integrate without modifying existing code
2. **Reproducibility**: All experiments use fixed random seeds, comprehensive logging, and versioned hyperparameters
3. **Academic Rigor**: Documentation follows research standards with mathematical notation, citations, and explicit methodology
4. **Extensibility**: Architecture supports future extensions including multi-task learning, transfer learning, and real-time BCI applications

## Architecture

### System Architecture Diagram

```mermaid
graph TB
    subgraph "Existing Pipeline"
        A[Data Loader] --> B[Feature Extraction]
        B --> C[Supervised Models]
        C --> D[Evaluation]
    end
    
    subgraph "RL Integration - New Components"
        B --> E[EEG Environment Wrapper]
        E --> F{RL Agent Factory}
        F --> G[DQN Agent]
        F --> H[PPO Agent]
        F --> I[A3C Agent]
        G --> J[RL Training Loop]
        H --> J
        I --> J
        J --> K[RL Evaluation]
        K --> L[Comparative Analysis]
        D --> L
    end
    
    style E fill:#e1f5ff
    style F fill:#e1f5ff
    style G fill:#ffe1e1
    style H fill:#ffe1e1
    style I fill:#ffe1e1
    style J fill:#e1f5ff
    style K fill:#e1f5ff
    style L fill:#fff4e1
```

### Component Interaction Flow

```mermaid
sequenceDiagram
    participant Main as Main Pipeline
    participant Config as Configuration
    participant Env as EEG Environment
    participant Agent as RL Agent
    participant Logger as Training Logger
    participant Eval as Evaluation Module
    
    Main->>Config: Load RL_CONFIG
    alt RL_ENABLED = True
        Main->>Env: Initialize EEG_Environment(train_data)
        Main->>Agent: Create RL_Agent(algorithm, hyperparams)
        loop Training Episodes (1000)
            Agent->>Env: reset()
            Env-->>Agent: initial_state
            loop Episode Steps
                Agent->>Env: step(action)
                Env-->>Agent: (next_state, reward, done, info)
                Agent->>Agent: update_policy()
            end
            Agent->>Logger: log_episode_metrics()
        end
        Agent->>Agent: save_model()
        Main->>Eval: evaluate_rl_agents(test_data)
        Eval->>Eval: compare_with_supervised_baseline()
    else RL_ENABLED = False
        Main->>Main: Execute supervised pipeline only
    end
```

### Architecture Layers

1. **Data Layer** (Existing): Feature extraction from raw EEG (.bdf files) → 12 frequency-domain features + metadata
2. **Environment Layer** (New): Gymnasium-compatible wrapper presenting EEG features as RL states
3. **Agent Layer** (New): Three RL algorithm implementations with uniform interface
4. **Training Layer** (New): Episode-based training loop with checkpointing and logging
5. **Evaluation Layer** (Modified): Extended to include RL metrics and comparative analysis


## Components and Interfaces

### 1. EEG Environment Wrapper (`src/rl_environment.py`)

**Purpose**: Adapt EEG classification task to Gymnasium-compatible RL environment interface.

**Class Definition**:
```python
class EEGEnvironment(gym.Env):
    """
    Gymnasium-compatible environment for EEG classification using RL.
    
    State Space: Normalized EEG features (12 frequency-domain + metadata)
    Action Space: Discrete(2) - {0: HC, 1: PD}
    Reward: +1.0 for correct classification, -1.0 for incorrect
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray, mode: str = "train"):
        """
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            mode: "train" or "test" for data loader selection
        """
        
    def reset(self) -> Tuple[np.ndarray, dict]:
        """Reset environment to first sample, return initial state."""
        
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute action, return (next_state, reward, terminated, truncated, info).
        
        Args:
            action: 0 (HC) or 1 (PD)
            
        Returns:
            next_state: Next EEG feature vector
            reward: +1.0 (correct) or -1.0 (incorrect)
            terminated: True if all samples processed
            truncated: False (no time limits)
            info: {"true_label": int, "episode_accuracy": float}
        """
        
    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Normalize features to zero mean, unit variance."""
        
    def _compute_reward(self, action: int, true_label: int) -> float:
        """Reward function: +1.0 correct, -1.0 incorrect."""
```

**State Space Specification**:
- **Dimensions**: Variable based on available metadata (minimum 12, maximum 19)
- **Base Features** (12): delta, theta, alpha, beta, delta_theta_ratio, alpha_theta_ratio, beta_alpha_ratio, mean, std, variance, max, min
- **Metadata Features** (7, optional): age, gender, hand, MMSE, NAART, disease_duration, rl_deficits, season
- **Normalization**: StandardScaler (μ=0, σ=1) applied to all features
- **Missing Data Handling**: Median imputation for missing metadata

**Action Space Specification**:
- **Type**: Discrete(2)
- **Actions**: {0: Classify as Healthy Control, 1: Classify as Parkinson's Disease}

**Reward Function**:
- **Correct Classification**: R(s, a) = +1.0
- **Incorrect Classification**: R(s, a) = -1.0
- **Episode Cumulative Reward**: R_episode = Σ R(s_t, a_t)

**Episode Termination**:
- **Condition**: All training samples processed (one epoch)
- **Episode Length**: Equal to number of training samples (variable per split)


### 2. RL Agent Base Interface (`src/rl_agent.py`)

**Purpose**: Define uniform interface for all RL algorithms.

**Abstract Base Class**:
```python
class RLAgent(ABC):
    """Abstract base class for RL agents."""
    
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        Args:
            state_dim: Dimensionality of state space
            action_dim: Number of discrete actions
            config: Hyperparameter dictionary from RL_CONFIG
        """
        
    @abstractmethod
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Select action given state (with optional exploration)."""
        
    @abstractmethod
    def update(self, transition: Tuple) -> dict:
        """
        Update agent parameters given experience.
        
        Args:
            transition: (state, action, reward, next_state, done)
            
        Returns:
            metrics: {"loss": float, "q_value": float, ...}
        """
        
    @abstractmethod
    def save_model(self, path: str):
        """Save model weights and metadata."""
        
    @abstractmethod
    def load_model(self, path: str):
        """Load pretrained model."""
        
    def train(self, env: EEGEnvironment, num_episodes: int) -> dict:
        """
        Generic training loop (can be overridden).
        
        Returns:
            history: {"episode_rewards": [], "episode_accuracies": [], "losses": []}
        """
```

**Shared Utilities**:
```python
def build_mlp(input_dim: int, output_dim: int, hidden_dims: List[int]) -> nn.Module:
    """Construct multi-layer perceptron with ReLU activations."""
    
def polyak_update(target_net: nn.Module, source_net: nn.Module, tau: float):
    """Soft update: θ_target = τ*θ_source + (1-τ)*θ_target."""
```


### 3. DQN Agent (`src/rl_agents/dqn_agent.py`)

**Algorithm**: Deep Q-Network with experience replay and target network.

**Mathematical Formulation**:

**Q-Learning Update**:
```
Q(s, a) ← Q(s, a) + α[r + γ max_a' Q(s', a') - Q(s, a)]
```

**Neural Network Approximation**:
```
L(θ) = E[(r + γ max_a' Q(s', a'; θ^-) - Q(s, a; θ))²]
```

Where:
- θ: Current Q-network parameters
- θ^-: Target network parameters (updated every N steps)
- α: Learning rate
- γ: Discount factor (0 < γ < 1)

**Implementation**:
```python
class DQNAgent(RLAgent):
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        Hyperparameters (from config):
            - learning_rate: 0.001
            - gamma: 0.99
            - epsilon_start: 1.0
            - epsilon_end: 0.01
            - epsilon_decay: 0.995
            - buffer_size: 10000
            - batch_size: 32
            - target_update_freq: 100
            - hidden_dims: [128, 64]
        """
        self.q_network = build_mlp(state_dim, action_dim, config["hidden_dims"])
        self.target_network = build_mlp(state_dim, action_dim, config["hidden_dims"])
        self.replay_buffer = ReplayBuffer(config["buffer_size"])
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config["learning_rate"])
        
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            q_values = self.q_network(torch.FloatTensor(state))
            return q_values.argmax().item()
            
    def update(self, transition: Tuple) -> dict:
        """Store transition, sample batch, perform Q-learning update."""
        self.replay_buffer.add(transition)
        if len(self.replay_buffer) < self.batch_size:
            return {}
            
        batch = self.replay_buffer.sample(self.batch_size)
        # Compute TD target: y = r + γ max_a' Q_target(s', a')
        # Compute loss: MSE(Q(s,a), y)
        # Backprop and optimize
        
        self.update_target_network_if_needed()
        self.decay_epsilon()
        
        return {"loss": loss.item(), "q_mean": q_values.mean().item()}
```

**Replay Buffer**:
```python
class ReplayBuffer:
    """Circular buffer storing (s, a, r, s', done) tuples."""
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        
    def add(self, transition: Tuple):
        self.buffer.append(transition)
        
    def sample(self, batch_size: int) -> List[Tuple]:
        return random.sample(self.buffer, batch_size)
```


### 4. PPO Agent (`src/rl_agents/ppo_agent.py`)

**Algorithm**: Proximal Policy Optimization with clipped surrogate objective.

**Mathematical Formulation**:

**Clipped Surrogate Objective**:
```
L^CLIP(θ) = E[min(r_t(θ)Â_t, clip(r_t(θ), 1-ε, 1+ε)Â_t)]
```

Where:
- r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t) (probability ratio)
- Â_t: Advantage estimate using GAE
- ε: Clip parameter (typically 0.2)

**Generalized Advantage Estimation (GAE)**:
```
Â_t = Σ_{l=0}^∞ (γλ)^l δ_{t+l}
δ_t = r_t + γV(s_{t+1}) - V(s_t)
```

Where:
- γ: Discount factor
- λ: GAE parameter (0 ≤ λ ≤ 1)
- V: Value function approximator (critic)

**Implementation**:
```python
class PPOAgent(RLAgent):
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        Hyperparameters:
            - actor_lr: 3e-4
            - critic_lr: 1e-3
            - gamma: 0.99
            - clip_epsilon: 0.2
            - gae_lambda: 0.95
            - trajectory_length: 2048
            - num_epochs: 10
            - batch_size: 64
            - entropy_coef: 0.01
        """
        self.actor = build_mlp(state_dim, action_dim, config["hidden_dims"])
        self.critic = build_mlp(state_dim, 1, config["hidden_dims"])
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config["actor_lr"])
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config["critic_lr"])
        self.trajectory_buffer = []
        
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Sample action from policy distribution."""
        with torch.no_grad():
            logits = self.actor(torch.FloatTensor(state))
            probs = torch.softmax(logits, dim=-1)
            if explore:
                action = torch.multinomial(probs, 1).item()
            else:
                action = probs.argmax().item()
        return action, probs[action].item()  # Return action and prob for ratio
        
    def update(self, transition: Tuple) -> dict:
        """Collect trajectories, compute advantages, perform PPO updates."""
        self.trajectory_buffer.append(transition)
        
        if len(self.trajectory_buffer) < self.trajectory_length:
            return {}
            
        # Compute advantages using GAE
        advantages = self._compute_gae()
        
        # Perform multiple epochs of mini-batch updates
        for epoch in range(self.num_epochs):
            for batch in self._get_batches():
                # Compute probability ratio
                # Compute clipped objective
                # Update actor
                # Update critic
                
        self.trajectory_buffer.clear()
        return {"policy_loss": actor_loss.item(), "value_loss": critic_loss.item(), 
                "entropy": entropy.item(), "kl_div": kl.item()}
```


### 5. A3C Agent (`src/rl_agents/a3c_agent.py`)

**Algorithm**: Asynchronous Advantage Actor-Critic with parallel workers.

**Mathematical Formulation**:

**Actor Update (Policy Gradient)**:
```
∇_θ J(θ) = E[∇_θ log π_θ(a_t|s_t) A(s_t, a_t)]
```

**Critic Update (Value Function)**:
```
L(θ_v) = E[(R_t - V(s_t; θ_v))²]
```

**Advantage**:
```
A(s_t, a_t) = R_t - V(s_t)
R_t = Σ_{i=0}^{k-1} γ^i r_{t+i} + γ^k V(s_{t+k})  (k-step return)
```

**Entropy Regularization**:
```
L_total = L_policy + c_v * L_value - β * H(π(·|s))
```

Where:
- H(π): Entropy of policy distribution
- β: Entropy coefficient (encourages exploration)

**Implementation**:
```python
class A3CAgent(RLAgent):
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        Hyperparameters:
            - learning_rate: 1e-4
            - gamma: 0.99
            - num_workers: 4
            - n_step: 20
            - entropy_coef: 0.01
            - value_loss_coef: 0.5
        """
        self.global_network = ActorCriticNetwork(state_dim, action_dim, config["hidden_dims"])
        self.optimizer = SharedAdam(self.global_network.parameters(), lr=config["learning_rate"])
        self.workers = [A3CWorker(worker_id, self.global_network, config) 
                       for worker_id in range(config["num_workers"])]
        
    def train(self, env: EEGEnvironment, num_episodes: int) -> dict:
        """Launch parallel workers, aggregate results."""
        processes = []
        for worker in self.workers:
            p = mp.Process(target=worker.run, args=(env, num_episodes // self.num_workers))
            p.start()
            processes.append(p)
            
        for p in processes:
            p.join()
            
        return self._aggregate_worker_metrics()

class A3CWorker:
    def __init__(self, worker_id: int, global_network: nn.Module, config: dict):
        self.worker_id = worker_id
        self.global_network = global_network
        self.local_network = copy.deepcopy(global_network)
        
    def run(self, env: EEGEnvironment, num_episodes: int):
        """Worker training loop."""
        for episode in range(num_episodes):
            self.local_network.load_state_dict(self.global_network.state_dict())
            
            # Collect n-step trajectory
            trajectory = self._collect_trajectory(env, self.n_step)
            
            # Compute returns and advantages
            returns, advantages = self._compute_returns_advantages(trajectory)
            
            # Compute gradients locally
            loss = self._compute_loss(trajectory, advantages)
            
            # Thread-safe gradient update to global network
            with self.global_network.lock:
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.local_network.parameters(), max_norm=0.5)
                self._transfer_gradients()
                self.optimizer.step()
```

**Thread Safety**:
- Global network parameters protected by `threading.Lock()`
- SharedAdam optimizer ensures atomic parameter updates
- Each worker maintains local copy, syncs periodically


### 6. Training Module (`src/rl_training.py`)

**Purpose**: Orchestrate RL agent training with checkpointing and logging.

**Main Training Function**:
```python
def train_rl_agents(X_train: np.ndarray, y_train: np.ndarray, 
                   X_test: np.ndarray, y_test: np.ndarray,
                   config: dict) -> dict:
    """
    Train all RL agents and return training histories.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data for evaluation
        config: RL_CONFIG dictionary
        
    Returns:
        results: {
            "DQN": {"history": {...}, "model_path": str},
            "PPO": {"history": {...}, "model_path": str},
            "A3C": {"history": {...}, "model_path": str}
        }
    """
    results = {}
    
    for algorithm in ["DQN", "PPO", "A3C"]:
        logger.info(f"Training {algorithm} agent...")
        
        # Create environment
        env = EEGEnvironment(X_train, y_train, mode="train")
        
        # Create agent
        agent = create_agent(algorithm, env.observation_space.shape[0], 
                           env.action_space.n, config[algorithm])
        
        # Train with checkpointing
        history = agent.train(env, num_episodes=config["num_episodes"])
        
        # Evaluate on test set
        test_metrics = evaluate_agent(agent, X_test, y_test)
        
        # Save model
        model_path = save_agent(agent, algorithm)
        
        results[algorithm] = {
            "history": history,
            "test_metrics": test_metrics,
            "model_path": model_path
        }
        
    return results

def create_agent(algorithm: str, state_dim: int, action_dim: int, config: dict) -> RLAgent:
    """Factory function for agent creation."""
    if algorithm == "DQN":
        return DQNAgent(state_dim, action_dim, config)
    elif algorithm == "PPO":
        return PPOAgent(state_dim, action_dim, config)
    elif algorithm == "A3C":
        return A3CAgent(state_dim, action_dim, config)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

def checkpoint_callback(agent: RLAgent, episode: int, checkpoint_freq: int):
    """Save checkpoint at regular intervals."""
    if episode % checkpoint_freq == 0:
        path = f"outputs/models/rl/{agent.__class__.__name__}_ep{episode}.pth"
        agent.save_model(path)
        logger.info(f"Checkpoint saved: {path}")
```

**Training Loop Integration**:
```python
# In main.py, add conditional RL training stage:
if config.RL_CONFIG.get("RL_ENABLED", False):
    from src import rl_training
    rl_results = rl_training.train_rl_agents(X_train, y_train, X_test, y_test, config.RL_CONFIG)
```


### 7. Evaluation Module Extension (`src/rl_evaluation.py`)

**Purpose**: Comprehensive evaluation and comparison of RL agents vs supervised baselines.

**Evaluation Functions**:
```python
def evaluate_rl_agent(agent: RLAgent, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluate trained RL agent on test set.
    
    Returns:
        metrics: {
            "accuracy": float,
            "precision": float,
            "recall": float,
            "f1_score": float,
            "roc_auc": float,
            "confusion_matrix": np.ndarray
        }
    """
    env = EEGEnvironment(X_test, y_test, mode="test")
    predictions = []
    true_labels = []
    
    state, info = env.reset()
    done = False
    
    while not done:
        action = agent.select_action(state, explore=False)  # Greedy evaluation
        next_state, reward, terminated, truncated, info = env.step(action)
        predictions.append(action)
        true_labels.append(info["true_label"])
        state = next_state
        done = terminated or truncated
    
    return compute_classification_metrics(true_labels, predictions)

def compare_models(supervised_results: pd.DataFrame, rl_results: dict) -> pd.DataFrame:
    """
    Create unified comparison table.
    
    Returns:
        comparison_df: DataFrame with columns:
            - Model: str (e.g., "DQN", "GradientBoosting")
            - Model_Type: str ("RL" or "Supervised")
            - Accuracy: float
            - Precision: float
            - Recall: float
            - F1_Score: float
            - ROC_AUC: float
            - Training_Time: float (seconds)
    """
    rows = []
    
    # Add supervised models
    for _, row in supervised_results.iterrows():
        rows.append({
            "Model": row["Model"],
            "Model_Type": "Supervised",
            "Accuracy": row["Test Accuracy"],
            ...
        })
    
    # Add RL agents
    for algorithm, results in rl_results.items():
        rows.append({
            "Model": algorithm,
            "Model_Type": "RL",
            "Accuracy": results["test_metrics"]["accuracy"],
            ...
        })
    
    df = pd.DataFrame(rows)
    df = df.sort_values("Accuracy", ascending=False)
    df.to_csv("outputs/models/rl_vs_supervised_comparison.csv", index=False)
    
    return df

def analyze_convergence(history: dict, algorithm: str) -> dict:
    """
    Analyze RL training convergence.
    
    Returns:
        analysis: {
            "convergence_episode": int,  # Episode where performance plateaus
            "final_episode_reward": float,
            "final_episode_accuracy": float,
            "reward_stability": float  # Std dev of last 100 episodes
        }
    """
    rewards = np.array(history["episode_rewards"])
    
    # Moving average with window size 50
    window = 50
    ma_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
    
    # Find convergence point (where MA changes < 2% for 100 episodes)
    convergence_ep = find_stability_point(ma_rewards, threshold=0.02, window=100)
    
    return {
        "convergence_episode": convergence_ep,
        "final_episode_reward": rewards[-1],
        "final_episode_accuracy": history["episode_accuracies"][-1],
        "reward_stability": np.std(rewards[-100:])
    }
```


### 8. Visualization Extension (`src/rl_visualization.py`)

**Purpose**: Generate RL-specific plots for analysis and comparison.

**Visualization Functions**:
```python
def plot_training_curves(history: dict, algorithm: str, save_dir: str):
    """
    Plot episode reward and accuracy over training.
    
    Creates:
        - outputs/plots/rl/{algorithm}_episode_rewards.png
        - outputs/plots/rl/{algorithm}_episode_accuracy.png
        - outputs/plots/rl/{algorithm}_loss.png
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Episode rewards with moving average
    axes[0].plot(history["episode_rewards"], alpha=0.3, label="Raw")
    axes[0].plot(moving_average(history["episode_rewards"], 50), label="MA(50)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Cumulative Reward")
    axes[0].set_title(f"{algorithm} - Episode Rewards")
    axes[0].legend()
    
    # Episode accuracy
    axes[1].plot(history["episode_accuracies"])
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{algorithm} - Episode Accuracy")
    
    # Loss curves
    axes[2].plot(history["losses"])
    axes[2].set_xlabel("Update Step")
    axes[2].set_ylabel("Loss")
    axes[2].set_title(f"{algorithm} - Training Loss")
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{algorithm}_training_curves.png", dpi=300)

def plot_model_comparison(comparison_df: pd.DataFrame, save_path: str):
    """
    Bar chart comparing all models by accuracy.
    
    Creates: outputs/plots/rl/model_comparison.png
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ["#FF6B6B" if model_type == "RL" else "#4ECDC4" 
              for model_type in comparison_df["Model_Type"]]
    
    ax.bar(comparison_df["Model"], comparison_df["Accuracy"], color=colors)
    ax.set_xlabel("Model")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("RL vs Supervised Learning - Test Accuracy Comparison")
    ax.axhline(y=comparison_df["Accuracy"].mean(), color='gray', linestyle='--', 
               label=f"Mean: {comparison_df['Accuracy'].mean():.3f}")
    ax.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

def plot_convergence_analysis(all_histories: dict, save_path: str):
    """
    Compare convergence speeds across algorithms.
    
    Creates: outputs/plots/rl/convergence_comparison.png
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for algorithm, history in all_histories.items():
        rewards = moving_average(history["episode_rewards"], window=50)
        ax.plot(rewards, label=algorithm)
    
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average Reward (MA-50)")
    ax.set_title("RL Algorithm Convergence Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
```


## Data Models

### Configuration Schema

**RL_CONFIG Dictionary** (in `src/config.py`):
```python
RL_CONFIG = {
    # Global RL settings
    "RL_ENABLED": False,  # Toggle RL training
    "num_episodes": 1000,
    "checkpoint_freq": 100,
    "random_seed": 42,
    
    # DQN hyperparameters
    "DQN": {
        "learning_rate": 0.001,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.995,
        "buffer_size": 10000,
        "batch_size": 32,
        "target_update_freq": 100,
        "hidden_dims": [128, 64]
    },
    
    # PPO hyperparameters
    "PPO": {
        "actor_lr": 3e-4,
        "critic_lr": 1e-3,
        "gamma": 0.99,
        "clip_epsilon": 0.2,
        "gae_lambda": 0.95,
        "trajectory_length": 2048,
        "num_epochs": 10,
        "batch_size": 64,
        "entropy_coef": 0.01,
        "hidden_dims": [128, 64]
    },
    
    # A3C hyperparameters
    "A3C": {
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "num_workers": 4,
        "n_step": 20,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,
        "hidden_dims": [128, 64]
    }
}
```

### Model Persistence Schema

**Saved Model File Structure** (`outputs/models/rl/{algorithm}_final.pth`):
```python
{
    "metadata": {
        "algorithm": str,
        "timestamp": str,  # ISO 8601 format
        "state_dim": int,
        "action_dim": int,
        "hyperparameters": dict,
        "convergence_episode": int,
        "final_test_accuracy": float
    },
    "model_state_dict": OrderedDict,  # PyTorch state dict
    "optimizer_state_dict": OrderedDict  # For resumable training
}
```

**Training History File** (`outputs/models/rl/{algorithm}_history.json`):
```json
{
    "algorithm": "DQN",
    "episode_rewards": [float, ...],
    "episode_accuracies": [float, ...],
    "episode_lengths": [int, ...],
    "losses": [float, ...],
    "additional_metrics": {
        "q_values": [float, ...],  # DQN only
        "policy_entropy": [float, ...],  # PPO/A3C only
        "kl_divergence": [float, ...]  # PPO only
    },
    "convergence_analysis": {
        "convergence_episode": int,
        "final_reward": float,
        "reward_stability": float
    }
}
```

### Evaluation Results Schema

**Comparison CSV** (`outputs/models/rl_vs_supervised_comparison.csv`):
```csv
Model,Model_Type,Accuracy,Precision,Recall,F1_Score,ROC_AUC,Training_Time_Sec,Convergence_Episode
DQN,RL,0.8234,0.8156,0.8412,0.8282,0.8901,1423.5,678
PPO,RL,0.8167,0.8098,0.8301,0.8198,0.8845,1897.3,812
A3C,RL,0.8091,0.8023,0.8245,0.8133,0.8778,1654.2,734
GradientBoosting,Supervised,0.8456,0.8389,0.8534,0.8461,0.9123,12.4,N/A
SVM,Supervised,0.8301,0.8245,0.8412,0.8327,0.8967,8.7,N/A
LogisticRegression,Supervised,0.8123,0.8067,0.8234,0.8149,0.8801,3.2,N/A
RidgeClassifier,Supervised,0.8078,0.8012,0.8198,0.8104,0.8756,2.9,N/A
```


## Correctness Properties

### Applicability Assessment

After analyzing all acceptance criteria, this RL integration feature is **PARTIALLY SUITABLE** for property-based testing. The feature includes:

1. **Core RL algorithms (DQN, PPO, A3C)**: NOT suitable for PBT
   - Stochastic neural network training with non-deterministic exploration
   - Emergent behavior from complex optimization dynamics
   - Correctness measured by empirical performance, not formal properties
   - Computationally prohibitive to run 100+ training iterations

2. **Infrastructure components**: NOT suitable for PBT
   - File I/O, logging, configuration management
   - Better tested with integration tests and examples

3. **Data processing and validation**: SUITABLE for PBT
   - State space construction, normalization, imputation
   - Reward function determinism
   - Model save/load round-trips
   - Configuration validation

**Decision**: We will write property-based tests for the **data processing and validation logic** (subset of requirements), and use integration tests with mocked/toy environments for the RL training algorithms themselves.

### Core Data Processing Properties

**Core Data Processing Properties**: These test the pure functions that prepare data for RL:


### Property 1: Configuration Discount Factor Validation

*For any* RL agent configuration dictionary, if the discount factor (gamma) is provided, the agent initialization SHALL enforce the constraint 0 < γ < 1.0, rejecting invalid configurations with clear error messages.

**Validates: Requirements 1.3**

**Rationale**: The discount factor must be strictly between 0 and 1 for RL convergence guarantees. Values outside this range lead to mathematical instability (γ ≥ 1 causes divergence, γ ≤ 0 violates Bellman optimality).

### Property 2: State Space Band Ratio Computation

*For any* set of EEG frequency band power values (delta, theta, alpha, beta > 0), the computed band ratios SHALL equal the manual calculation:
- delta_theta_ratio = delta / (theta + ε)
- alpha_theta_ratio = alpha / (theta + ε)  
- beta_alpha_ratio = beta / (alpha + ε)

where ε = 1e-8 prevents division by zero.

**Validates: Requirements 2.2**

**Rationale**: Band ratios are critical EEG features. Property ensures numerical stability and mathematical correctness across all possible band power combinations.

### Property 3: State Space Metadata Inclusion

*For any* subset of metadata fields (age, gender, MMSE, NAART, disease_duration, etc.) present in a feature vector, the constructed state space SHALL include exactly those normalized metadata fields, excluding fields that are missing/NaN.

**Validates: Requirements 2.3**

**Rationale**: Flexible metadata handling ensures environment works with partial metadata. Property verifies conditional inclusion logic across all possible metadata presence patterns.

### Property 4: Feature Normalization Statistical Properties

*For any* batch of feature vectors (n_samples × n_features), after applying StandardScaler normalization, the normalized features SHALL satisfy:
- Mean ≈ 0 (within tolerance |μ| < 0.01)
- Variance ≈ 1 (within tolerance |σ² - 1| < 0.01)

**Validates: Requirements 2.4**

**Rationale**: Proper normalization is critical for neural network training stability. Property ensures normalization maintains statistical properties across all feature distributions.

### Property 5: Missing Value Imputation Correctness

*For any* feature vector with missing values and a precomputed median dictionary, after imputation, all previously-NaN values SHALL equal their corresponding median values from the dictionary, while non-missing values remain unchanged.

**Validates: Requirements 2.5**

**Rationale**: Imputation must preserve existing data while filling missing values deterministically. Property ensures correct imputation across all missing data patterns.

### Property 6: Agent Action Probability/Q-Value Validity

*For any* valid state vector, when an RL agent (DQN, PPO, A3C) computes action values:
- DQN: Q-values SHALL be finite real numbers (not NaN or Inf)
- PPO/A3C: Action probabilities SHALL sum to 1.0 (±0.01) and each probability ∈ [0, 1]

**Validates: Requirements 3.4**

**Rationale**: Invalid action values indicate numerical instability or implementation errors. Property catches NaN propagation, exploding gradients, or malformed probability distributions.

### Property 7: Reward Function Determinism

*For any* (action, true_label) pair, the reward function SHALL return identical reward values when called multiple times with the same inputs (stateless determinism).

**Validates: Requirements 4.6**

**Rationale**: Stochastic reward functions violate RL assumptions and prevent reproducibility. Property ensures reward computation is a pure function.

### Property 8: F1-Based Reward Normalization Bounds

*For any* sequence of classification actions and true labels within an episode, if F1-score-based reward is enabled, the computed reward SHALL satisfy -1.0 ≤ reward ≤ +1.0.

**Validates: Requirements 4.3**

**Rationale**: Reward bounds prevent gradient explosion and ensure stable learning. Property verifies normalization works across all possible action sequences.

### Property 9: Environment Reset Idempotence

*For any* EEG environment instance, calling reset() multiple times consecutively SHALL:
- Return the same initial state vector (deterministic initial state)
- Reset episode step counter to 0
- Reset cumulative reward to 0

**Validates: Requirements 8.2**

**Rationale**: Reset must be idempotent for reproducibility and proper episode boundaries. Property ensures reset fully reinitializes environment state.

### Property 10: Environment Sequential Sample Iteration

*For any* dataset loaded into an EEG environment, stepping through a complete episode SHALL visit all samples exactly once in sequential order (indices 0, 1, 2, ..., n-1).

**Validates: Requirements 8.4**

**Rationale**: Sequential iteration ensures each sample is classified exactly once per episode. Property prevents skipped samples or duplicate visits.

### Property 11: Model Save/Load Prediction Preservation

*For any* trained RL agent and test state vector, after saving the model to disk and loading it into a new agent instance, predictions on the same state SHALL match the original predictions (action indices must be identical).

**Validates: Requirements 12.3**

**Rationale**: Save/load must preserve model behavior for reproducibility and deployment. Property verifies serialization preserves decision-making.

### Property 12: Model File Format Detection

*For any* combination of file extensions (.pth for PyTorch, .json for JSON) and actual file content formats, the model loading function SHALL correctly detect format mismatches and either:
- Attempt automatic conversion if formats are incompatible but convertible
- Raise a clear error message if formats are incompatible and non-convertible

**Validates: Requirements 12.6**

**Rationale**: Robust format handling prevents silent corruption or cryptic errors. Property ensures file format detection works across all format combinations.

---

### Reflection and Consolidation

After reviewing all properties:

- **Properties 2 and 5** are kept separate because they test different aspects (computation correctness vs. imputation correctness)
- **Properties 4 and 3** test different concerns (normalization statistics vs. metadata selection logic)
- **Property 6** combines validation for all three RL algorithms since the validity checks are structurally similar
- **Properties 7 and 8** are kept separate (determinism vs. bounds checking)
- **Properties 9, 10, 11, 12** test distinct environment/persistence behaviors without redundancy

All properties provide unique validation value and are kept in the final specification.


## Error Handling

### Error Categories and Handling Strategies

#### 1. Configuration Errors

**Invalid Hyperparameters**:
- **Error**: Discount factor γ not in (0, 1), negative learning rates, invalid network architectures
- **Handling**: Raise `ValueError` with descriptive message during agent initialization
- **Recovery**: User corrects RL_CONFIG and re-runs

**Missing Configuration Keys**:
- **Error**: Required hyperparameter missing from RL_CONFIG
- **Handling**: Raise `KeyError` with list of missing keys and required structure
- **Recovery**: User adds missing configuration parameters

#### 2. Environment Errors

**Invalid State Dimensions**:
- **Error**: Feature vector dimension mismatch between environment and agent
- **Handling**: Raise `DimensionMismatchError` with expected vs. actual dimensions
- **Recovery**: Reinitialize agent with correct state dimension

**Data Loading Failures**:
- **Error**: Unable to load training/test data, corrupted CSV files
- **Handling**: Raise `DataLoadError`, log full file path and error details
- **Recovery**: User verifies data file integrity

**Normalization Failures**:
- **Error**: Constant features (zero variance) causing division by zero in StandardScaler
- **Handling**: Log warning, add small epsilon to variance, continue with imperfect normalization
- **Recovery**: Automatic - feature is not normalized but training continues

#### 3. Training Errors

**Numerical Instability**:
- **Error**: NaN or Inf in loss, Q-values, or gradients during training
- **Handling**: 
  - Log current episode number, loss value, model state
  - Save emergency checkpoint to `outputs/models/rl/emergency_checkpoint_{timestamp}.pth`
  - Raise `NumericalInstabilityError`
- **Recovery**: User reduces learning rate or adjusts network architecture

**Convergence Failure**:
- **Error**: No improvement in performance after N episodes (e.g., N=500)
- **Handling**: Log warning but continue training (not a hard error)
- **Recovery**: User may stop training early or adjust hyperparameters

**Out of Memory (OOM)**:
- **Error**: GPU or CPU memory exhausted during training
- **Handling**: 
  - Catch `torch.cuda.OutOfMemoryError`
  - Log episode number and memory usage
  - Attempt fallback to CPU if on GPU
  - If CPU also fails, save checkpoint and raise error
- **Recovery**: User reduces batch size or network size

#### 4. Model Persistence Errors

**Save Failure**:
- **Error**: Unable to write model file (disk full, permissions)
- **Handling**: Retry save to alternate location (user home directory), log both attempts
- **Recovery**: User resolves disk/permission issues

**Load Failure**:
- **Error**: Corrupted model file, version mismatch, missing file
- **Handling**: 
  - Attempt to load metadata separately to diagnose issue
  - Raise `ModelLoadError` with diagnostic information
  - Suggest re-training if file is corrupted
- **Recovery**: User provides valid model file or re-trains

**Format Mismatch**:
- **Error**: .pth file contains JSON data or vice versa
- **Handling**: 
  - Detect format by attempting to parse both ways
  - Attempt automatic conversion if possible
  - If conversion fails, raise `FormatMismatchError` with clear instructions
- **Recovery**: User provides correctly-formatted file

#### 5. Evaluation Errors

**Empty Test Set**:
- **Error**: Test data has zero samples
- **Handling**: Raise `ValueError` with message "Test set is empty, cannot evaluate"
- **Recovery**: User verifies data split configuration

**Prediction Failure**:
- **Error**: Agent raises exception during prediction on test sample
- **Handling**: 
  - Log problematic sample index and features
  - Skip sample and continue evaluation
  - Report number of failed predictions in final metrics
- **Recovery**: Automatic - evaluation completes with reduced test set

### Error Logging Standards

All errors SHALL be logged with the following structure:
```python
logger.error(
    f"[{error_type}] {error_message}",
    extra={
        "timestamp": datetime.now().isoformat(),
        "component": component_name,
        "episode": current_episode,
        "hyperparameters": config_dict,
        "stack_trace": traceback.format_exc()
    }
)
```

Critical errors (numerical instability, OOM) SHALL additionally trigger:
1. Model checkpoint save (if training has progressed > 10 episodes)
2. Diagnostic information dump (memory usage, gradient norms, loss history)
3. Email notification (if configured in RL_CONFIG)


## Testing Strategy

### Testing Philosophy

This RL integration requires a **multi-layered testing approach** combining property-based tests (for data processing), unit tests (for deterministic components), integration tests (for RL algorithms), and system tests (for end-to-end pipeline):

1. **Property-Based Tests**: Validate data processing logic across wide input ranges
2. **Unit Tests**: Test specific examples, edge cases, and deterministic functions
3. **Integration Tests**: Verify RL algorithm training with toy datasets
4. **System Tests**: End-to-end pipeline execution with RL enabled/disabled

### Testing Layers

#### Layer 1: Property-Based Tests (Hypothesis/PyTest)

**Scope**: Pure data processing and validation functions

**Framework**: [Hypothesis](https://hypothesis.readthedocs.io/) with PyTest integration

**Test File**: `tests/test_rl_properties.py`

**Configuration**:
```python
from hypothesis import given, strategies as st, settings
import hypothesis.extra.numpy as npst

# Run 100 iterations per property (minimum for RL numeric stability)
@settings(max_examples=100, deadline=None)
```

**Property Tests**:

1. **test_config_gamma_validation_property** (Property 1)
   - Generator: Floats in ranges (-10, 0), [0, 0], (0, 1), [1, 10)
   - Assertion: Only 0 < γ < 1 accepted, others raise ValueError

2. **test_band_ratio_computation_property** (Property 2)
   - Generator: Positive floats for delta, theta, alpha, beta
   - Assertion: Computed ratios match manual calculation with epsilon handling

3. **test_metadata_inclusion_property** (Property 3)
   - Generator: Random subsets of metadata fields with NaN patterns
   - Assertion: State includes exactly non-NaN metadata fields

4. **test_normalization_statistics_property** (Property 4)
   - Generator: Random feature matrices (varying shapes, distributions)
   - Assertion: Normalized features have μ ≈ 0, σ² ≈ 1

5. **test_imputation_correctness_property** (Property 5)
   - Generator: Feature vectors with random NaN patterns + median dict
   - Assertion: NaN values replaced with medians, others unchanged

6. **test_agent_action_value_validity_property** (Property 6)
   - Generator: Random state vectors within valid feature ranges
   - Assertion: Q-values finite, probabilities sum to 1 and in [0,1]

7. **test_reward_determinism_property** (Property 7)
   - Generator: Random (action, label) pairs
   - Assertion: Multiple calls return identical rewards

8. **test_f1_reward_bounds_property** (Property 8)
   - Generator: Random action sequences and label sequences
   - Assertion: F1-based rewards in [-1, 1]

9. **test_environment_reset_idempotence_property** (Property 9)
   - Generator: Random datasets
   - Assertion: Multiple resets return identical initial states

10. **test_sequential_iteration_property** (Property 10)
    - Generator: Random datasets of varying sizes
    - Assertion: Episode visits indices 0, 1, ..., n-1 in order

11. **test_model_save_load_preservation_property** (Property 11)
    - Generator: Random trained models (small networks) + test states
    - Assertion: Predictions identical before and after save/load

12. **test_format_detection_property** (Property 12)
    - Generator: Random file format combinations (.pth/.json content/extension)
    - Assertion: Format mismatches detected and handled correctly

**Property Test Tags**:
Each property test SHALL include a docstring comment:
```python
"""
Feature: rl-integration, Property N: [property text]
Validates: Requirements X.Y
"""
```


#### Layer 2: Unit Tests (PyTest)

**Scope**: Specific examples, edge cases, interface conformance

**Test File**: `tests/test_rl_units.py`

**Example-Based Tests**:

1. **test_agent_interface_conformance**
   - Verify all three agents (DQN, PPO, A3C) implement RLAgent interface
   - Check method signatures match abstract base class

2. **test_action_space_structure**
   - Verify env.action_space == gym.spaces.Discrete(2)
   - Test action-to-label mapping (0→HC, 1→PD)

3. **test_reward_values**
   - Correct classification returns exactly +1.0
   - Incorrect classification returns exactly -1.0

4. **test_state_space_dimensions**
   - Create environment, verify state shape matches expected
   - Test with/without metadata to verify dimension changes

5. **test_environment_step_return_structure**
   - Call step(action), verify return is 5-tuple
   - Verify types: (np.ndarray, float, bool, bool, dict)

6. **test_episode_termination**
   - Process all samples, verify done=True on last step
   - Verify info dict contains expected statistics

7. **test_backward_compatibility**
   - Run pipeline with RL_ENABLED=False
   - Verify outputs match baseline (supervised-only)

8. **test_config_loading**
   - Verify RL_CONFIG has expected structure
   - Test agents load hyperparameters correctly

9. **test_model_save_creates_files**
   - Train agent briefly, call save_model()
   - Verify .pth and .json files created

10. **test_checkpoint_frequency**
    - Mock training loop, verify checkpoints at correct intervals

**Edge Cases**:

1. **test_empty_dataset**: Environment with 0 samples raises error
2. **test_single_sample_dataset**: Episode with 1 sample terminates correctly
3. **test_all_nan_metadata**: Imputation handles entirely missing metadata
4. **test_constant_features**: Normalization handles zero-variance features
5. **test_model_load_missing_file**: Clear error when model file doesn't exist


#### Layer 3: Integration Tests (PyTest with Fixtures)

**Scope**: RL algorithm training with small synthetic datasets

**Test File**: `tests/test_rl_integration.py`

**Fixtures**:
```python
@pytest.fixture
def toy_dataset():
    """Generate small synthetic EEG dataset (20 samples, 2 classes)."""
    X = np.random.randn(20, 19)  # 12 EEG features + 7 metadata
    y = np.random.randint(0, 2, size=20)  # Binary labels
    return X, y

@pytest.fixture
def toy_environment(toy_dataset):
    """Create EEG environment with toy dataset."""
    X, y = toy_dataset
    return EEGEnvironment(X, y, mode="train")
```

**Integration Tests**:

1. **test_dqn_training_convergence**
   - Train DQN on toy dataset for 50 episodes
   - Verify:
     - No errors/exceptions during training
     - Loss decreases over time (not necessarily converges)
     - Final episode reward > initial episode reward
     - Q-values remain finite (no NaN/Inf)
   - **Not testing**: Specific accuracy (dataset is synthetic)
   - **Runtime**: ~2-3 minutes

2. **test_ppo_training_convergence**
   - Train PPO on toy dataset for 50 episodes
   - Verify:
     - No errors during training
     - Policy entropy starts high, may decrease (exploration→exploitation)
     - KL divergence remains bounded
     - Final performance ≥ initial performance
   - **Runtime**: ~3-4 minutes

3. **test_a3c_training_multiprocessing**
   - Train A3C with 2 workers on toy dataset for 50 episodes
   - Verify:
     - All workers complete without deadlocks
     - Global network receives updates from workers
     - Final performance ≥ initial performance
     - No race conditions (deterministic with fixed seed)
   - **Runtime**: ~4-5 minutes

4. **test_rl_evaluation_pipeline**
   - Train agent on toy train set (15 samples)
   - Evaluate on toy test set (5 samples)
   - Verify:
     - All metrics computed (accuracy, precision, recall, F1, ROC-AUC)
     - Metrics in valid ranges [0, 1]
     - No errors during evaluation

5. **test_comparison_table_generation**
   - Train all 3 RL agents + load supervised models
   - Generate comparison table
   - Verify:
     - Table includes all models (7 total: 3 RL + 4 supervised)
     - All columns present
     - Sorted by accuracy

6. **test_checkpoint_save_and_resume**
   - Train agent for 20 episodes, save checkpoint
   - Load checkpoint, continue training for 10 more episodes
   - Verify total training history has 30 episodes

7. **test_tensorboard_logging**
   - Train agent with TensorBoard enabled
   - Verify event files created in outputs/tensorboard/rl/
   - Verify logged metrics include: loss, reward, accuracy

**Mocking Strategy**:
- **No mocking for RL algorithms**: Integration tests run real training
- **Mock expensive operations**: Large file I/O, external API calls
- **Use small datasets**: Toy data ensures fast test execution


#### Layer 4: System Tests (End-to-End)

**Scope**: Full pipeline execution with real data

**Test File**: `tests/test_rl_system.py`

**System Tests**:

1. **test_pipeline_with_rl_enabled**
   - Set RL_ENABLED=True
   - Run complete pipeline: data loading → feature extraction → supervised training → RL training → evaluation
   - Verify:
     - Pipeline completes without errors
     - All output files created (models, plots, logs, comparison table)
     - RL models achieve reasonable accuracy (> 50% on binary classification)
   - **Runtime**: ~20-30 minutes (full RL training)
   - **Frequency**: Run nightly or before releases, not on every commit

2. **test_pipeline_with_rl_disabled**
   - Set RL_ENABLED=False
   - Run complete pipeline
   - Verify:
     - Pipeline completes successfully
     - Only supervised models trained
     - No RL directories/files created
     - Outputs match baseline (regression test)
   - **Runtime**: ~2-3 minutes
   - **Frequency**: Run on every commit

3. **test_reproducibility_with_fixed_seed**
   - Set random seed = 42
   - Train DQN agent twice independently
   - Verify:
     - Training histories are identical (episode rewards, losses)
     - Final model predictions are identical
   - **Purpose**: Ensures reproducibility for research
   - **Runtime**: ~10 minutes

4. **test_gpu_vs_cpu_consistency**
   - Train same agent on GPU and CPU (with same seed)
   - Verify predictions are identical (±1e-5 tolerance for floating-point)
   - **Purpose**: Ensures device-independent behavior
   - **Runtime**: ~15 minutes
   - **Conditional**: Only run if GPU available

### Test Execution Strategy

**Continuous Integration (CI)**:
```bash
# Fast tests (run on every commit) - ~5 minutes
pytest tests/test_rl_units.py tests/test_rl_properties.py -v

# Medium tests (run on pull requests) - ~20 minutes  
pytest tests/test_rl_integration.py -v

# Slow tests (run nightly) - ~30 minutes
pytest tests/test_rl_system.py -v --run-slow
```

**Test Coverage Goals**:
- **Unit tests**: 90%+ coverage of data processing modules
- **Property tests**: 100% coverage of properties 1-12
- **Integration tests**: All three RL algorithms trained successfully
- **System tests**: End-to-end pipeline with RL enabled/disabled

**Test Data Management**:
- **Toy datasets**: Generated in fixtures (small, synthetic)
- **Real datasets**: Subset of actual EEG data (5 samples per class) for system tests
- **Fixtures**: Shared fixtures in `tests/conftest.py`

### Manual Testing Checklist

For PhD research validation (not automated):

1. **Convergence Analysis**:
   - Train each algorithm for 1000 episodes
   - Manually inspect convergence plots
   - Verify plateau detection algorithm works correctly

2. **Performance Comparison**:
   - Compare RL agents to supervised baselines
   - Verify RL achieves competitive performance (within 5% of best supervised model)
   - Document cases where RL outperforms/underperforms

3. **Hyperparameter Sensitivity**:
   - Vary learning rates, network sizes, exploration parameters
   - Document impact on convergence and final performance

4. **Qualitative Analysis**:
   - Inspect learned policies (which features drive decisions?)
   - Analyze failure cases (which samples are consistently misclassified?)
   - Compare RL decision boundaries to supervised models


## Implementation Roadmap

### Phase 1: Foundation (Week 1)

**Objectives**: Set up RL infrastructure without training

1. Create Git branch: `feature/rl_integration`
2. Update `requirements.txt`:
   ```
   torch>=2.0.0
   gymnasium>=0.29.0
   tensorboard>=2.14.0
   hypothesis>=6.98.0  # For property-based testing
   ```
3. Add RL_CONFIG to `src/config.py`
4. Implement EEG environment wrapper (`src/rl_environment.py`)
5. Write property-based tests for environment (Properties 2-5, 9-10)
6. **Validation**: All environment property tests pass

### Phase 2: DQN Implementation (Week 2)

**Objectives**: Implement and validate DQN agent

1. Implement replay buffer (`src/rl_agents/replay_buffer.py`)
2. Implement DQN agent (`src/rl_agents/dqn_agent.py`)
3. Write unit tests for DQN components
4. Write integration test: train DQN on toy dataset
5. Test DQN with real data (50 episodes, verify no crashes)
6. **Validation**: DQN trains successfully, integration test passes

### Phase 3: PPO Implementation (Week 3)

**Objectives**: Implement and validate PPO agent

1. Implement GAE computation utilities
2. Implement PPO agent (`src/rl_agents/ppo_agent.py`)
3. Write unit tests for PPO components
4. Write integration test: train PPO on toy dataset
5. Test PPO with real data (50 episodes)
6. **Validation**: PPO trains successfully, integration test passes

### Phase 4: A3C Implementation (Week 4)

**Objectives**: Implement and validate A3C agent with multiprocessing

1. Implement shared optimizer and network structures
2. Implement A3C worker and coordinator (`src/rl_agents/a3c_agent.py`)
3. Write unit tests for A3C thread safety
4. Write integration test: train A3C with 2 workers on toy dataset
5. Test A3C with real data (50 episodes, 4 workers)
6. **Validation**: A3C trains successfully without deadlocks, integration test passes

### Phase 5: Training Loop Integration (Week 5)

**Objectives**: Integrate RL training into main pipeline

1. Implement training module (`src/rl_training.py`)
2. Implement checkpointing and logging
3. Update `main.py` with conditional RL training stage
4. Test backward compatibility (RL_ENABLED=False)
5. Test full pipeline with RL_ENABLED=True
6. **Validation**: Pipeline runs successfully both with and without RL, system tests pass

### Phase 6: Evaluation and Visualization (Week 6)

**Objectives**: Comprehensive evaluation framework

1. Implement RL evaluation module (`src/rl_evaluation.py`)
2. Implement convergence analysis functions
3. Implement comparison table generation
4. Implement RL visualization module (`src/rl_visualization.py`)
5. Generate all plots and comparison metrics
6. **Validation**: Comparison table generated, all visualizations created

### Phase 7: Testing and Validation (Week 7)

**Objectives**: Complete test suite and validation

1. Write all remaining property-based tests (Properties 1, 6-8, 11-12)
2. Write all unit tests for edge cases
3. Write system tests (reproducibility, GPU/CPU consistency)
4. Run full test suite, achieve >90% coverage
5. Perform manual hyperparameter sensitivity analysis
6. **Validation**: All tests pass, coverage goals met

### Phase 8: Documentation and Research Analysis (Week 8)

**Objectives**: Research-grade documentation and analysis

1. Update README.md with RL integration section:
   - Motivation and research questions
   - Algorithm descriptions with equations
   - State/action/reward specifications
   - Training procedure and hyperparameters
   - Results interpretation guidelines
   - Future work directions
2. Train all agents for 1000 episodes (production run)
3. Generate final comparison results
4. Analyze convergence patterns and performance
5. Document findings and insights
6. Write technical report (optional: for publication)
7. **Validation**: README complete, production training successful, results documented

### Phase 9: Peer Review and Refinement (Week 9)

**Objectives**: Code review and refinement

1. Internal code review (check style, documentation, tests)
2. Run full test suite one final time
3. Validate backward compatibility thoroughly
4. Address any review feedback
5. Finalize Git commits with clean history
6. **Validation**: Code review approved, all tests passing

### Phase 10: Integration and Future Planning (Week 10)

**Objectives**: Merge to main and plan extensions

1. Final validation: train all agents on full dataset
2. Generate publication-ready results
3. Merge `feature/rl_integration` to `main` (local only, no push)
4. Tag release: `v1.0.0-rl-poc`
5. Document future research directions:
   - Multi-task learning (classify PD subtypes)
   - Transfer learning (pretrain on related EEG tasks)
   - Attention mechanisms (identify discriminative EEG channels)
   - Real-time BCI applications
6. **Validation**: Feature fully integrated, ready for research publication


## Dependencies and Infrastructure

### Python Dependencies

**Core RL Framework**:
```
torch>=2.0.0              # PyTorch for neural networks
gymnasium>=0.29.0         # RL environment interface (successor to OpenAI Gym)
tensorboard>=2.14.0       # Training visualization and logging
```

**Existing Dependencies** (already in project):
```
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
mne>=1.5.0               # EEG preprocessing
matplotlib>=3.7.0
seaborn>=0.12.0
```

**Testing Dependencies**:
```
pytest>=7.4.0
hypothesis>=6.98.0        # Property-based testing
pytest-cov>=4.1.0        # Coverage reporting
pytest-timeout>=2.1.0    # Prevent hanging tests
```

### Hardware Requirements

**Minimum**:
- CPU: 4 cores (for A3C multiprocessing)
- RAM: 8 GB
- Storage: 2 GB (for models, logs, checkpoints)

**Recommended**:
- CPU: 8+ cores
- RAM: 16 GB
- GPU: NVIDIA GPU with 4+ GB VRAM (CUDA 11.8+)
- Storage: 10 GB (with full experiment logs)

**GPU Acceleration**:
- RL training benefits significantly from GPU (3-5× speedup)
- Automatic CPU fallback if GPU unavailable
- All algorithms tested on both CPU and GPU for consistency

### Directory Structure

```
eeg/
├── src/
│   ├── rl_environment.py          # NEW: Gymnasium environment wrapper
│   ├── rl_agent.py                # NEW: Abstract base class
│   ├── rl_training.py             # NEW: Training orchestration
│   ├── rl_evaluation.py           # NEW: Evaluation and comparison
│   ├── rl_visualization.py        # NEW: RL-specific plots
│   ├── rl_agents/                 # NEW: Algorithm implementations
│   │   ├── __init__.py
│   │   ├── dqn_agent.py
│   │   ├── ppo_agent.py
│   │   ├── a3c_agent.py
│   │   └── replay_buffer.py
│   ├── config.py                  # MODIFIED: Add RL_CONFIG
│   ├── (existing modules...)
│
├── tests/                         # NEW: Test suite
│   ├── conftest.py                # Shared fixtures
│   ├── test_rl_properties.py     # Property-based tests
│   ├── test_rl_units.py          # Unit tests
│   ├── test_rl_integration.py    # Integration tests
│   └── test_rl_system.py         # System tests
│
├── outputs/
│   ├── models/
│   │   ├── rl/                    # NEW: RL model storage
│   │   │   ├── DQN_final.pth
│   │   │   ├── DQN_history.json
│   │   │   ├── PPO_final.pth
│   │   │   ├── PPO_history.json
│   │   │   ├── A3C_final.pth
│   │   │   └── A3C_history.json
│   │   └── rl_vs_supervised_comparison.csv  # NEW
│   │
│   ├── plots/
│   │   └── rl/                    # NEW: RL visualizations
│   │       ├── DQN_training_curves.png
│   │       ├── PPO_training_curves.png
│   │       ├── A3C_training_curves.png
│   │       ├── model_comparison.png
│   │       └── convergence_comparison.png
│   │
│   ├── logs/
│   │   └── rl_training.log        # NEW: RL training logs
│   │
│   └── tensorboard/
│       └── rl/                    # NEW: TensorBoard event files
│           ├── DQN/
│           ├── PPO/
│           └── A3C/
│
├── main.py                        # MODIFIED: Add RL training stage
├── requirements.txt               # MODIFIED: Add RL dependencies
├── README.md                      # MODIFIED: Add RL documentation
└── .gitignore                     # MODIFIED: Ignore large checkpoints
```

### Git Workflow

**Branching Strategy**:
```bash
# Create feature branch (local only, no remote push)
git checkout -b feature/rl_integration

# Atomic commits for each component
git commit -m "[RL] Environment: Implement Gymnasium wrapper"
git commit -m "[RL] DQN: Implement agent with experience replay"
git commit -m "[RL] PPO: Implement actor-critic with GAE"
git commit -m "[RL] A3C: Implement asynchronous training"
git commit -m "[RL] Training: Integrate RL into main pipeline"
git commit -m "[RL] Evaluation: Add comparison framework"
git commit -m "[RL] Tests: Add property-based test suite"
git commit -m "[RL] Docs: Update README with RL section"

# Merge to main after PoC validation (local only)
git checkout main
git merge feature/rl_integration
git tag v1.0.0-rl-poc
```

**.gitignore Additions**:
```gitignore
# RL-specific ignores
outputs/models/rl/*_ep*.pth        # Intermediate checkpoints (>10MB)
outputs/tensorboard/rl/            # TensorBoard event files (large)
*.pyc
__pycache__/
.hypothesis/                       # Hypothesis cache
.pytest_cache/
```

**Commit Message Convention**:
- Prefix: `[RL]` for all RL-related commits
- Format: `[RL] Component: Brief description`
- Include issue/requirement references if applicable


## Security and Performance Considerations

### Security Considerations

**Model File Integrity**:
- Model files (.pth) should be validated before loading
- Check file size bounds (reject files >100MB as potentially malicious)
- Verify PyTorch version compatibility before deserialization
- Use `torch.load(..., weights_only=True)` to prevent arbitrary code execution

**Data Privacy**:
- EEG data contains sensitive medical information
- Ensure model checkpoints do not leak patient identifiers
- Anonymize any logged feature values in debug output
- Do not include raw EEG data in model artifacts

**Dependency Security**:
- Pin exact versions in `requirements.txt` for reproducibility
- Periodically audit dependencies for security vulnerabilities
- Use virtual environment isolation for all experiments

**Multi-Processing Safety** (A3C):
- Workers share memory via PyTorch tensors (thread-safe)
- Use proper locks for global network updates
- Timeout mechanisms prevent deadlocked workers

### Performance Considerations

**Training Performance**:

| Algorithm | CPU (8 cores) | GPU (RTX 3080) | Memory Usage |
|-----------|---------------|----------------|--------------|
| DQN       | ~45 min       | ~12 min        | ~2 GB RAM    |
| PPO       | ~60 min       | ~18 min        | ~3 GB RAM    |
| A3C       | ~50 min       | ~15 min        | ~4 GB RAM    |

*For 1000 episodes on dataset with ~100 samples*

**Optimization Strategies**:

1. **Batch Processing**:
   - DQN: Batch size 32 for GPU efficiency
   - PPO: Trajectory length 2048 for stable updates
   - A3C: 4 workers for optimal CPU utilization

2. **Memory Management**:
   - Experience replay buffer capped at 10,000 transitions
   - Automatic garbage collection after episode completion
   - Gradient checkpointing for large networks (if needed)

3. **Numerical Stability**:
   - Gradient clipping (max_norm=0.5) prevents exploding gradients
   - Epsilon terms in divisions (ε=1e-8) prevent NaN
   - Log-space computations for probability ratios in PPO

4. **Checkpointing Strategy**:
   - Save every 100 episodes (balance between safety and I/O overhead)
   - Emergency checkpoints on errors (critical safety net)
   - Keep only last 3 checkpoints to conserve disk space

**Inference Performance**:
- Agent prediction: <1ms per sample (CPU)
- Full test set evaluation (100 samples): <100ms
- Negligible overhead compared to EEG preprocessing (seconds per file)

**Scalability**:
- Current design: Single machine, small dataset (~100-500 samples)
- Future scaling: Distributed training with Ray/RLlib for larger datasets
- Bottleneck: EEG preprocessing (not RL training) for production deployment


## Future Extensions and Research Directions

This PoC establishes the foundation for several advanced research directions:

### 1. Multi-Task Reinforcement Learning

**Objective**: Simultaneously learn multiple related tasks (PD subtype classification, severity prediction, medication response)

**Approach**:
- Multi-head policy network (shared feature extractor, task-specific output heads)
- Task-weighted reward function: R_total = Σ w_i * R_task_i
- Transfer learning across related EEG classification tasks

**Benefits**:
- Improved data efficiency through knowledge sharing
- Better generalization across tasks
- Clinically richer predictions

### 2. Attention Mechanisms for Interpretability

**Objective**: Identify which EEG features and channels drive RL decisions

**Approach**:
- Integrate self-attention layers into policy network
- Visualize attention weights over features and time
- Compare attention patterns to clinical domain knowledge

**Benefits**:
- Interpretable RL policies for clinical trust
- Discover novel EEG biomarkers for Parkinson's Disease
- Guide feature engineering based on learned importance

### 3. Transfer Learning from Related Domains

**Objective**: Pretrain RL agents on large public EEG datasets, fine-tune on PD data

**Approach**:
- Pretrain on PhysioNet EEG datasets (sleep stages, motor imagery)
- Fine-tune on target PD classification task
- Compare zero-shot, few-shot, and full fine-tuning performance

**Benefits**:
- Overcome small dataset limitations
- Learn robust EEG feature representations
- Accelerate convergence on target task

### 4. Meta-Reinforcement Learning

**Objective**: Learn to adapt quickly to new patients or recording conditions

**Approach**:
- Model-Agnostic Meta-Learning (MAML) for fast adaptation
- Train on distribution of PD classification tasks (different patients)
- Evaluate few-shot adaptation to new patients

**Benefits**:
- Personalized classification models
- Robustness to inter-patient variability
- Reduced data requirements per patient

### 5. Real-Time Brain-Computer Interface (BCI)

**Objective**: Deploy trained RL agents for real-time EEG classification in clinical settings

**Approach**:
- Streaming EEG classification (windowed online inference)
- Model quantization for edge device deployment
- Uncertainty estimation for reliable clinical predictions

**Benefits**:
- Point-of-care diagnostic assistance
- Continuous monitoring of PD progression
- Closed-loop neurostimulation control

### 6. Hierarchical Reinforcement Learning

**Objective**: Learn compositional policies (high-level: select feature groups, low-level: classify)

**Approach**:
- Options framework: meta-policy selects feature attention, sub-policies classify
- Temporal abstraction over EEG segments
- Hierarchical reward structure

**Benefits**:
- Improved exploration efficiency
- Interpretable hierarchical decisions
- Transfer of high-level strategies across tasks

### 7. Offline RL for Retrospective Analysis

**Objective**: Learn from historical EEG datasets without live interaction

**Approach**:
- Conservative Q-Learning (CQL) or Implicit Q-Learning (IQL)
- Train on static dataset of (EEG, diagnosis, outcome) tuples
- Counterfactual reasoning: "What if different classification threshold?"

**Benefits**:
- No need for expensive new data collection
- Leverage existing clinical archives
- Safer exploration (no live patient interaction)

### Research Questions for Future Work

1. **Convergence**: Do RL agents consistently converge to optimal policies on this task?
2. **Sample Efficiency**: How many EEG samples needed for competitive performance?
3. **Generalization**: How well do RL policies generalize to new patients/recording sites?
4. **Interpretability**: Can we extract clinically meaningful rules from learned policies?
5. **Comparison to Supervised**: Under what conditions does RL outperform supervised learning?
6. **Robustness**: How sensitive are RL agents to hyperparameters and initialization?

### Publication and Dissemination

**Target Venues**:
- **Conferences**: NeurIPS (ML), ICML (RL), IEEE EMBC (Biomedical Engineering)
- **Journals**: Journal of Neural Engineering, IEEE Transactions on Biomedical Engineering

**Expected Contributions**:
- Novel application of RL to PD EEG classification
- Comparative analysis: RL vs. supervised learning on biomedical signals
- Open-source codebase for reproducibility
- Insights on when RL is appropriate for medical signal classification

**Timeline**:
- PoC Completion: Week 10
- Extended Experiments: Months 3-6
- Manuscript Preparation: Months 7-9
- Submission: Month 10

---

## Conclusion

This design document specifies a comprehensive, research-grade integration of Reinforcement Learning capabilities into an existing Parkinson's Disease EEG classification pipeline. The design prioritizes:

1. **Modularity**: RL components integrate without modifying existing code
2. **Reproducibility**: Fixed seeds, comprehensive logging, versioned hyperparameters
3. **Testability**: Multi-layered testing including property-based tests for correctness
4. **Academic Rigor**: Mathematical formulations, research documentation, extensibility
5. **Backward Compatibility**: Existing pipeline remains fully functional

The implementation follows a 10-week roadmap progressing from foundation to production-ready PoC. Property-based testing validates core data processing logic, while integration tests verify RL algorithm correctness on toy datasets. The evaluation framework enables rigorous comparison between RL and supervised learning approaches.

This PoC establishes a foundation for advanced research directions including multi-task learning, attention mechanisms, transfer learning, and real-time BCI applications, positioning the work for high-impact publication and clinical translation.


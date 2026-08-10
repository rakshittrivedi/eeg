# Implementation Plan: RL Integration for Parkinson's Disease EEG Classification

## Overview

Incrementally integrates three reinforcement learning algorithms (DQN, PPO, A3C) into an existing Python-based supervised learning pipeline for EEG classification. Each phase builds on the previous, starting with foundational infrastructure and ending with complete evaluation and research documentation. The implementation uses Python with PyTorch, Gymnasium, and Hypothesis for property-based testing.

## Tasks

- [x] 1. Set up project infrastructure and Git workflow
  - Create local Git branch `feature/rl_integration`
  - Add RL dependencies to `requirements.txt`: `torch>=2.0.0`, `gymnasium>=0.29.0`, `tensorboard>=2.14.0`, `hypothesis>=6.98.0`
  - Add `.gitignore` entry for large checkpoint files: `outputs/models/rl/*.pth`
  - Create directory structure: `src/rl_agents/`, `tests/`, `outputs/models/rl/`, `outputs/plots/rl/`, `outputs/logs/`, `outputs/tensorboard/rl/`
  - Create `src/rl_agents/__init__.py`
  - _Requirements: 15.1, 15.2, 15.5, 17.1, 17.2_


- [x] 2. Implement RL configuration in `src/config.py`
  - [x] 2.1 Add `RL_CONFIG` dictionary with global settings and algorithm-specific hyperparameters
    - Include global settings: `RL_ENABLED` (default `False`), `num_episodes`, `checkpoint_freq`, `random_seed`
    - Include DQN hyperparameters: `learning_rate`, `gamma`, `epsilon_start`, `epsilon_end`, `epsilon_decay`, `buffer_size`, `batch_size`, `target_update_freq`, `hidden_dims`
    - Include PPO hyperparameters: `actor_lr`, `critic_lr`, `gamma`, `clip_epsilon`, `gae_lambda`, `trajectory_length`, `num_epochs`, `batch_size`, `entropy_coef`, `hidden_dims`
    - Include A3C hyperparameters: `learning_rate`, `gamma`, `num_workers`, `n_step`, `entropy_coef`, `value_loss_coef`, `hidden_dims`
    - _Requirements: 11.1, 11.2, 11.3, 11.5, 11.6_

  - [x]* 2.2 Write property test for configuration gamma validation
    - **Property 1: Configuration discount factor validation**
    - **Validates: Requirements 1.3**
    - Test that only discount factors 0 < γ < 1.0 are accepted
    - Generate test cases with gamma values in ranges: (-10, 0), [0], (0, 1), [1, 10)
    - Verify ValueError raised for invalid values with descriptive messages


- [x] 3. Implement EEG Environment wrapper (`src/rl_environment.py`)
  - [x] 3.1 Create `EEGEnvironment` class implementing Gymnasium interface
    - Implement `__init__(X, y, mode)` with dataset loading and normalization setup
    - Define observation_space as `Box` with dynamic dimensions based on feature count
    - Define action_space as `Discrete(2)` for binary classification
    - Initialize StandardScaler for feature normalization
    - Compute median dictionary for missing value imputation
    - _Requirements: 8.1, 2.1, 2.2, 2.3, 2.6, 3.1, 3.2_

  - [x] 3.2 Implement state normalization and imputation methods
    - Implement `_normalize_state(state)` using StandardScaler (zero mean, unit variance)
    - Implement `_impute_missing_values(state)` using median dictionary
    - Handle epsilon for division-by-zero in band ratio computations (epsilon=1e-8)
    - _Requirements: 2.4, 2.5, 2.2_

  - [x]* 3.3 Write property tests for state space processing
    - **Property 2: State space band ratio computation**
    - **Validates: Requirements 2.2**
    - Test band ratios (delta/theta, alpha/theta, beta/alpha) match manual calculation with epsilon
    - Generate random positive float values for delta, theta, alpha, beta bands

  - [x]* 3.4 Write property test for metadata inclusion logic
    - **Property 3: State space metadata inclusion**
    - **Validates: Requirements 2.3**
    - Test that state includes exactly non-NaN metadata fields
    - Generate random subsets of metadata with varying NaN patterns

  - [x]* 3.5 Write property test for normalization statistics
    - **Property 4: Feature normalization statistical properties**
    - **Validates: Requirements 2.4**
    - Test normalized features have mean ≈ 0 and variance ≈ 1 (tolerance < 0.01)
    - Generate random feature matrices with varying shapes and distributions

  - [x]* 3.6 Write property test for missing value imputation
    - **Property 5: Missing value imputation correctness**
    - **Validates: Requirements 2.5**
    - Test NaN values replaced with medians, non-missing values unchanged
    - Generate feature vectors with random NaN patterns and median dictionaries


  - [x] 3.7 Implement `reset()` method
    - Return first sample as initial state with info dict
    - Reset internal counters (current_step=0, cumulative_reward=0)
    - Reset episode statistics (correct_predictions, total_predictions)
    - _Requirements: 8.2_

  - [x] 3.8 Implement `step(action)` method
    - Map action (0 or 1) to classification prediction
    - Compute reward using `_compute_reward(action, true_label)`: +1.0 correct, -1.0 incorrect
    - Increment step counter and move to next sample
    - Set terminated=True when all samples processed, truncated=False
    - Return (next_state, reward, terminated, truncated, info) with episode statistics
    - _Requirements: 8.3, 8.4, 8.5, 4.1, 4.2_

  - [x]* 3.9 Write property tests for reward function
    - **Property 7: Reward function determinism**
    - **Validates: Requirements 4.6**
    - Test reward function returns identical values for same (action, label) pairs
    - Generate random action-label combinations, call reward function multiple times

  - [x]* 3.10 Write property test for environment reset idempotence
    - **Property 9: Environment reset idempotence**
    - **Validates: Requirements 8.2**
    - Test multiple consecutive resets return identical initial states
    - Verify episode counters reset to zero

  - [x]* 3.11 Write property test for sequential sample iteration
    - **Property 10: Environment sequential sample iteration**
    - **Validates: Requirements 8.4**
    - Test complete episode visits all samples in order (indices 0 to n-1)
    - Generate datasets of varying sizes, verify sequential visitation


- [x] 4. Implement base RL agent interface (`src/rl_agent.py`)
  - [x] 4.1 Create abstract `RLAgent` base class with uniform interface
    - Define abstract methods: `select_action(state, explore)`, `update(transition)`, `save_model(path)`, `load_model(path)`
    - Implement generic `train(env, num_episodes)` method with episode loop
    - Add configuration validation for gamma in `__init__`: raise ValueError if not 0 < gamma < 1
    - _Requirements: 1.3, 1.4, 1.6_

  - [x] 4.2 Implement shared utility functions
    - Implement `build_mlp(input_dim, output_dim, hidden_dims)` to construct neural networks with ReLU activations
    - Implement `polyak_update(target_net, source_net, tau)` for soft target network updates
    - _Requirements: 5.1, 5.4, 6.1_

  - [x]* 4.3 Write unit tests for agent interface conformance
    - Test all three agents (DQN, PPO, A3C) implement RLAgent interface methods
    - Verify method signatures match abstract base class


- [x] 5. Implement DQN agent (`src/rl_agents/dqn_agent.py`)
  - [x] 5.1 Implement replay buffer class
    - Create `ReplayBuffer` with circular buffer (deque) for storing transitions
    - Implement `add(transition)` to store (s, a, r, s', done) tuples
    - Implement `sample(batch_size)` to return random mini-batch
    - Implement `__len__()` to return current buffer size
    - _Requirements: 5.2_

  - [x] 5.2 Implement DQN agent class inheriting from RLAgent
    - Initialize Q-network and target network using `build_mlp` with hidden_dims from config
    - Initialize replay buffer with configurable buffer_size
    - Initialize Adam optimizer with configurable learning_rate
    - Initialize epsilon for epsilon-greedy exploration with decay schedule
    - Store hyperparameters: gamma, batch_size, target_update_freq
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.6_

  - [x] 5.3 Implement epsilon-greedy action selection in `select_action()`
    - If exploring and random() < epsilon: return random action
    - Otherwise: return argmax of Q-network output (greedy action)
    - Return action as integer (0 or 1)
    - _Requirements: 5.3_

  - [x] 5.4 Implement Q-learning update in `update()`
    - Store transition in replay buffer
    - If buffer size < batch_size: return early with empty metrics
    - Sample mini-batch from replay buffer
    - Compute TD targets: y = r + gamma * max_a' Q_target(s', a') for non-terminal states
    - Compute loss: MSE(Q(s, a), y)
    - Backpropagate and optimize Q-network
    - Update target network every target_update_freq steps using hard copy
    - Decay epsilon: epsilon *= epsilon_decay
    - Return metrics dict with loss and mean Q-value
    - _Requirements: 5.2, 5.4, 5.5, 5.7_

  - [x]* 5.5 Write property test for agent action value validity
    - **Property 6: Agent action probability/Q-value validity**
    - **Validates: Requirements 3.4**
    - Test DQN Q-values are finite (not NaN or Inf) for any valid state
    - Generate random state vectors within valid feature ranges

  - [x]* 5.6 Write integration test for DQN training convergence
    - Train DQN on toy synthetic dataset (20 samples, 2 classes) for 50 episodes
    - Verify no exceptions during training
    - Verify loss decreases over time
    - Verify Q-values remain finite throughout training


- [x] 6. Implement PPO agent (`src/rl_agents/ppo_agent.py`)
  - [x] 6.1 Implement PPO agent class with actor and critic networks
    - Initialize actor network using `build_mlp(state_dim, action_dim, hidden_dims)`
    - Initialize critic network using `build_mlp(state_dim, 1, hidden_dims)`
    - Initialize separate Adam optimizers: actor_optimizer (actor_lr), critic_optimizer (critic_lr)
    - Store hyperparameters: gamma, clip_epsilon, gae_lambda, trajectory_length, num_epochs, batch_size, entropy_coef
    - Initialize empty trajectory buffer
    - _Requirements: 6.1, 6.2, 6.6_

  - [x] 6.2 Implement action selection and trajectory collection
    - Implement `select_action(state, explore)`: sample from softmax policy if exploring, argmax if greedy
    - Return action integer and log-probability for PPO ratio computation
    - Collect transitions in trajectory buffer including states, actions, log_probs, rewards, values, dones
    - _Requirements: 6.2_

  - [x] 6.3 Implement GAE advantage computation
    - Compute temporal difference residuals: delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    - Compute GAE advantages: A_t = sum((gamma * gae_lambda)^l * delta_{t+l})
    - Normalize advantages to zero mean, unit variance
    - _Requirements: 6.5_

  - [x] 6.4 Implement PPO update step
    - Wait for trajectory_length steps before updating
    - Perform num_epochs of mini-batch updates
    - Compute probability ratio: r_t = exp(log_prob_new - log_prob_old)
    - Compute clipped surrogate: min(r_t * A_t, clip(r_t, 1-clip_epsilon, 1+clip_epsilon) * A_t)
    - Add entropy bonus and critic value loss
    - Log policy entropy and KL divergence; emit warning if either equals zero
    - Clear trajectory buffer after update
    - _Requirements: 6.2, 6.3, 6.4, 6.7, 6.8_

  - [x]* 6.5 Write property test for PPO action probability validity
    - **Property 6: Agent action probability/Q-value validity (PPO)**
    - **Validates: Requirements 3.4**
    - Test PPO action probabilities sum to 1.0 (±0.01) and each ∈ [0, 1]
    - Generate random state vectors within valid feature ranges

  - [x]* 6.6 Write property test for F1-reward normalization bounds
    - **Property 8: F1-based reward normalization bounds**
    - **Validates: Requirements 4.3**
    - Test F1-based episode reward is always in [-1.0, +1.0]
    - Generate random action sequences and true label sequences

  - [x]* 6.7 Write integration test for PPO training
    - Train PPO on toy dataset for 50 episodes
    - Verify no exceptions, KL divergence stays bounded
    - Verify entropy logs are produced


- [x] 7. Checkpoint: Verify single-threaded RL agents work correctly
  - Ensure all tests pass for configuration, environment, DQN, and PPO
  - Run integration tests: train DQN and PPO agents on toy dataset
  - Verify agents can save and load models without errors
  - Ask the user if questions arise


- [x] 8. Implement A3C agent (`src/rl_agents/a3c_agent.py`)
  - [x] 8.1 Implement shared actor-critic network and global structures
    - Create `ActorCriticNetwork` class with shared hidden layers and separate actor/critic heads
    - Use `build_mlp` for shared layers, output actor logits and critic value
    - Initialize global network and shared Adam optimizer (SharedAdam from PyTorch)
    - Add threading.Lock() for thread-safe parameter updates
    - _Requirements: 7.1, 7.2, 7.5_

  - [x] 8.2 Implement A3C worker class
    - Create `A3CWorker` with worker_id, local network (copy of global), and n_step trajectory collection
    - Implement `run(env, num_episodes)` method for worker training loop
    - Sync local network with global network at episode start
    - Collect n-step trajectories with states, actions, rewards
    - Compute n-step returns: R_t = sum(gamma^i * r_{t+i}) + gamma^n * V(s_{t+n})
    - Compute advantages: A_t = R_t - V(s_t)
    - _Requirements: 7.3, 7.4_

  - [x] 8.3 Implement thread-safe gradient updates
    - Compute loss locally: policy loss + value_loss_coef * value loss - entropy_coef * entropy
    - Compute gradients on local network
    - Use global lock to apply gradients to global network atomically
    - Clip gradients to max_norm=0.5 to prevent instability
    - _Requirements: 7.4, 7.5_

  - [x] 8.4 Implement A3C coordinator in main agent class
    - Initialize num_workers worker instances
    - Implement `train()` method that launches workers as multiprocessing.Process
    - Wait for all worker processes to complete
    - Aggregate metrics from all workers and return training history
    - _Requirements: 7.1, 7.6_

  - [x] 8.5 Implement model save/load for A3C
    - Save global network parameters to .pth file
    - Include metadata: timestamp, hyperparameters, convergence episode
    - Load parameters into global network
    - _Requirements: 7.7, 12.1, 12.4_

  - [x]* 8.6 Write integration test for A3C multiprocessing
    - Train A3C with 2 workers on toy dataset for 50 episodes
    - Verify all workers complete without deadlocks or race conditions
    - Verify global network receives updates
    - Test with fixed random seed for reproducibility


- [x] 9. Implement model persistence for all agents
  - [x] 9.1 Implement `save_model(path)` for DQN, PPO, A3C
    - Save model_state_dict and optimizer_state_dict using `torch.save()`
    - Save metadata: algorithm name, timestamp, state_dim, action_dim, hyperparameters, final_test_accuracy, convergence_episode
    - Use .pth format for PyTorch models
    - Handle disk write failures: retry to alternate location, log both attempts
    - _Requirements: 12.1, 12.4_

  - [x] 9.2 Implement `load_model(path)` for DQN, PPO, A3C
    - Load .pth file using `torch.load()`
    - Restore model_state_dict and optimizer_state_dict
    - Detect format mismatches (.pth vs .json) and attempt conversion or raise clear error
    - Handle corrupted files with diagnostic error messages
    - _Requirements: 12.3, 12.6_

  - [x] 9.3 Implement training history persistence
    - Save training history to JSON: episode_rewards, episode_accuracies, episode_lengths, losses, algorithm-specific metrics
    - Save convergence_analysis: convergence_episode, final_reward, reward_stability
    - Path: `outputs/models/rl/{algorithm_name}_history.json`
    - _Requirements: 12.2, 12.4_

  - [x]* 9.4 Write property test for model save/load preservation
    - **Property 11: Model save/load prediction preservation**
    - **Validates: Requirements 12.3**
    - Train small agent, save model, load into new instance
    - Test predictions on same state are identical before and after save/load

  - [x]* 9.5 Write property test for model file format detection
    - **Property 12: Model file format detection**
    - **Validates: Requirements 12.6**
    - Test combinations of file extensions (.pth, .json) and content formats
    - Verify format mismatches detected and handled (conversion or clear error)

  - [x]* 9.6 Write unit tests for model persistence edge cases
    - Test save with disk full / permission errors
    - Test load with missing file, corrupted file, version mismatch
    - Verify clear error messages in all failure cases


- [x] 10. Implement RL training module (`src/rl_training.py`)
  - [x] 10.1 Implement agent factory function
    - Create `create_agent(algorithm, state_dim, action_dim, config)` function
    - Return DQNAgent, PPOAgent, or A3CAgent based on algorithm string
    - Raise ValueError for unknown algorithm names
    - _Requirements: 9.2_

  - [x] 10.2 Implement checkpoint callback function
    - Create `checkpoint_callback(agent, episode, checkpoint_freq)` function
    - Save model checkpoint every checkpoint_freq episodes
    - Save to `outputs/models/rl/{algorithm}_ep{episode}.pth`
    - Log checkpoint save events
    - _Requirements: 9.4_

  - [x] 10.3 Implement main training orchestration function
    - Create `train_rl_agents(X_train, y_train, X_test, y_test, config)` function
    - Loop over algorithms: DQN, PPO, A3C
    - Create EEG environment for training data
    - Create agent using factory function
    - Call agent.train(env, num_episodes) with checkpointing
    - Evaluate on test set after training
    - Save final model and training history
    - Return results dict with history, test_metrics, model_path per algorithm
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [x] 10.4 Implement TensorBoard logging integration
    - Initialize SummaryWriter for each algorithm to `outputs/tensorboard/rl/{algorithm}/`
    - Log episode metrics: cumulative_reward, episode_accuracy, episode_length
    - Log training metrics: loss, Q-values (DQN), policy_entropy (PPO/A3C), KL divergence (PPO)
    - Log learning rate and epsilon (DQN) decay
    - _Requirements: 13.7_

  - [x] 10.5 Implement comprehensive logging setup
    - Configure Python logger to write to `outputs/logs/rl_training.log`
    - Log with timestamps and severity levels (INFO, WARNING, ERROR)
    - Log episode summaries: episode number, reward, accuracy, loss
    - Log random seeds for environment and agent initialization
    - On error: log full stack trace AND save emergency checkpoint (both operations required)
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5, 13.6_

  - [x]* 10.6 Write integration test for training pipeline
    - Test `train_rl_agents()` with toy dataset
    - Verify all three agents train without errors
    - Verify checkpoints created at correct intervals
    - Verify final models and history files saved


- [x] 11. Integrate RL training into main pipeline (`main.py`)
  - [x] 11.1 Add conditional RL training stage to pipeline
    - Import `rl_training` module conditionally (check if `RL_ENABLED` is True)
    - Add RL training stage to PIPELINE list after supervised model training
    - Call `rl_training.train_rl_agents(X_train, y_train, X_test, y_test, RL_CONFIG)`
    - Store RL results for downstream evaluation
    - _Requirements: 9.2, 9.7_

  - [x] 11.2 Verify backward compatibility
    - Test pipeline with `RL_ENABLED=False`: verify supervised-only execution
    - Compare outputs to baseline (before RL integration): verify identical results
    - Test pipeline runs successfully on systems without PyTorch/Gymnasium installed when RL_ENABLED=False
    - _Requirements: 16.1, 16.2, 16.3, 16.4, 16.6_

  - [x]* 11.3 Write system test for pipeline with RL enabled
    - Run full pipeline with RL_ENABLED=True on subset of real EEG data
    - Verify all output files created: models, plots, logs, comparison table
    - Verify RL models achieve >50% accuracy on binary classification
    - Runtime: ~20-30 minutes (mark as slow test)

  - [x]* 11.4 Write system test for pipeline with RL disabled
    - Run full pipeline with RL_ENABLED=False
    - Verify only supervised models trained
    - Verify no RL directories/files created
    - Compare outputs to baseline (regression test)


- [x] 12. Checkpoint: Ensure pipeline integration and backward compatibility
  - Ensure all tests pass including system tests
  - Run pipeline with RL_ENABLED=True and RL_ENABLED=False
  - Verify backward compatibility: supervised-only pipeline produces identical outputs to baseline
  - Verify RL training completes for all three algorithms
  - Ask the user if questions arise


- [x] 13. Implement RL evaluation module (`src/rl_evaluation.py`)
  - [x] 13.1 Implement RL agent evaluation function
    - Create `evaluate_rl_agent(agent, X_test, y_test)` function
    - Create test environment with EEG_Environment(X_test, y_test, mode="test")
    - Run agent through all test samples in greedy mode (explore=False)
    - Collect predictions and true labels
    - Compute classification metrics: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix
    - Return metrics dictionary
    - _Requirements: 10.1, 10.5_

  - [x] 13.2 Implement convergence analysis function
    - Create `analyze_convergence(history, algorithm)` function
    - Compute moving average of episode rewards (window size 50)
    - Find convergence point: where moving average stabilizes within 2% for 100 episodes
    - Compute reward stability: standard deviation of last 100 episodes
    - Return analysis dict: convergence_episode, final_episode_reward, final_episode_accuracy, reward_stability
    - _Requirements: 10.3, 10.4_

  - [x] 13.3 Implement model comparison function
    - Create `compare_models(supervised_results, rl_results)` function
    - Create unified DataFrame with columns: Model, Model_Type, Accuracy, Precision, Recall, F1_Score, ROC_AUC, Training_Time, Convergence_Episode
    - Include all supervised models (GradientBoosting, SVM, LogisticRegression, RidgeClassifier)
    - Include all RL agents (DQN, PPO, A3C)
    - Sort by accuracy descending
    - Save to `outputs/models/rl_vs_supervised_comparison.csv`
    - _Requirements: 10.2, 10.7_

  - [x]* 13.4 Write integration test for RL evaluation pipeline
    - Train agent on toy train set (15 samples)
    - Evaluate on toy test set (5 samples)
    - Verify all metrics computed and in valid ranges [0, 1]
    - Verify no errors during evaluation

  - [x]* 13.5 Write integration test for comparison table generation
    - Create mock supervised results and RL results
    - Generate comparison table
    - Verify table includes all models (7 total: 4 supervised + 3 RL)
    - Verify all required columns present
    - Verify sorting by accuracy


- [x] 14. Implement RL visualization module (`src/rl_visualization.py`)
  - [x] 14.1 Implement training curves visualization function
    - Create `plot_training_curves(history, algorithm, save_dir)` function
    - Create 3-panel figure: episode rewards with moving average, episode accuracy, training loss
    - Plot raw episode rewards (alpha=0.3) and moving average (window 50)
    - Save to `outputs/plots/rl/{algorithm}_training_curves.png` at 300 DPI
    - _Requirements: 9.6_

  - [x] 14.2 Implement model comparison bar chart function
    - Create `plot_model_comparison(comparison_df, save_path)` function
    - Create bar chart comparing test accuracy across all models
    - Color RL models differently from supervised models (red vs teal)
    - Add horizontal line for mean accuracy
    - Save to `outputs/plots/rl/model_comparison.png`
    - _Requirements: 10.6_

  - [x] 14.3 Implement convergence comparison function
    - Create `plot_convergence_analysis(all_histories, save_path)` function
    - Plot moving average rewards for all three RL algorithms on same axes
    - Add legend, grid, and axis labels
    - Save to `outputs/plots/rl/convergence_comparison.png`
    - _Requirements: 10.6_

  - [x] 14.4 Implement confusion matrix heatmap function
    - Create `plot_confusion_matrices(rl_results, save_dir)` function
    - Generate confusion matrix heatmap for each RL agent
    - Save to `outputs/plots/rl/{algorithm}_confusion_matrix.png`
    - _Requirements: 10.6_

  - [x]* 14.5 Write unit tests for visualization outputs
    - Test all plot functions create output files at expected paths
    - Test plot functions handle edge cases: empty data, single episode
    - Verify plot files are valid PNG images


- [x] 15. Implement error handling and logging infrastructure
  - [x] 15.1 Add configuration error handling
    - Validate RL_CONFIG structure at startup: check required keys present
    - Validate hyperparameter types and ranges (gamma in (0,1), learning_rate > 0)
    - Raise ValueError or KeyError with descriptive messages for invalid configs
    - _Requirements: Configuration Errors section_

  - [x] 15.2 Add environment error handling
    - Handle dimension mismatches between environment and agent
    - Handle data loading failures with clear error messages
    - Handle normalization failures for constant features: add epsilon, log warning
    - _Requirements: Environment Errors section_

  - [x] 15.3 Add training error handling
    - Detect numerical instability (NaN/Inf in loss, Q-values, gradients)
    - On numerical instability: log episode, save emergency checkpoint, raise error
    - Handle OOM errors: catch torch.cuda.OutOfMemoryError, fallback to CPU, retry
    - Log convergence warnings if no improvement after 500 episodes (not hard error)
    - _Requirements: Training Errors section_

  - [x] 15.4 Add model persistence error handling
    - Handle save failures: retry to alternate location, log both attempts
    - Handle load failures: detect corruption, provide diagnostic info, suggest re-training
    - Handle format mismatches: detect format, attempt conversion, raise clear error if fails
    - _Requirements: Model Persistence Errors section_

  - [x] 15.5 Add evaluation error handling
    - Handle empty test sets: raise ValueError with clear message
    - Handle prediction failures: log problematic sample, skip and continue, report failed count
    - _Requirements: Evaluation Errors section_

  - [x]* 15.6 Write unit tests for error handling
    - Test configuration validation catches invalid hyperparameters
    - Test numerical instability detection and emergency checkpoint save
    - Test OOM fallback to CPU
    - Test model load error messages for corrupted files


- [x] 16. Implement performance benchmarking module (`src/rl_benchmarking.py`)
  - [x] 16.1 Add training time measurement
    - Measure wall-clock time per episode using `time.time()`
    - Log total training time and average time per episode
    - Store training time in results dict and comparison CSV
    - _Requirements: 18.1, 18.2, 18.3_

  - [x] 16.2 Add GPU utilization logging (if available)
    - Check if CUDA is available using `torch.cuda.is_available()`
    - Log GPU memory usage and utilization using `torch.cuda.memory_allocated()` and `torch.cuda.utilization()`
    - Handle case where GPU not available gracefully
    - _Requirements: 18.4_

  - [x] 16.3 Compare RL training time to supervised baseline
    - Record supervised model training times
    - Add training time comparison to evaluation reports
    - Document expected training times in README
    - _Requirements: 18.5, 18.6_


- [x] 17. Update project documentation in README.md
  - [x] 17.1 Add "Reinforcement Learning Integration - Proof of Concept" section
    - Document motivation: exploring adaptive learning vs supervised baselines for biomedical signal classification
    - State research questions: Can RL match supervised performance? What are convergence characteristics?
    - Acknowledge exploratory nature of PoC phase
    - _Requirements: 14.1, 14.2, 14.9_

  - [x] 17.2 Document RL agent architectures with mathematical equations
    - Document DQN: Q-learning update equation, experience replay, target network
    - Document PPO: clipped surrogate objective, GAE equation, actor-critic architecture
    - Document A3C: parallel workers, n-step returns, advantage function, entropy regularization
    - Use LaTeX-style notation for equations
    - _Requirements: 14.3_

  - [x] 17.3 Document state space, action space, and reward function
    - State space: 12 EEG features + band ratios + optional metadata, normalized
    - Action space: Discrete(2) for binary classification (HC vs PD)
    - Reward function: +1.0 correct, -1.0 incorrect, optional F1-based variant
    - Include mathematical notation
    - _Requirements: 14.4_

  - [x] 17.4 Add methodology section
    - Training procedure: episode-based learning, checkpoint frequency, convergence criteria
    - Hyperparameters: document default values for all three algorithms
    - Evaluation metrics: accuracy, precision, recall, F1, ROC-AUC, convergence episode
    - _Requirements: 14.5_

  - [x] 17.5 Add results interpretation section
    - How to interpret RL performance metrics
    - Expected convergence behavior (stabilization after ~500-800 episodes)
    - Guidance on comparing RL to supervised baselines
    - _Requirements: 14.6_

  - [x] 17.6 Add installation and usage instructions
    - Virtual environment creation and dependency installation
    - Hardware requirements: 8GB RAM, GPU optional but recommended
    - Configuration: how to enable/disable RL training via RL_ENABLED flag
    - Troubleshooting: common installation issues with PyTorch, Gymnasium, TensorBoard
    - _Requirements: 17.3, 17.4, 17.5_

  - [x] 17.7 Add future work section
    - Multi-task RL: classify PD subtypes or severity levels
    - Transfer learning: pretrain on related EEG tasks
    - Attention mechanisms: identify discriminative EEG channels
    - Real-time BCI applications: online learning and deployment
    - _Requirements: 14.7_

  - [x] 17.8 Add citation and acknowledgment
    - Provide citation format: "Parkinson's Disease EEG Classification with Reinforcement Learning – Proof of Concept, [Author Name], 2026"
    - Acknowledge PoC phase and academic context
    - _Requirements: 14.8_


- [~] 18. Checkpoint: Complete all property-based tests and unit tests
  - Ensure all 12 property-based tests pass (Properties 1-12)
  - Ensure all unit tests pass for edge cases and interface conformance
  - Run full test suite: `pytest tests/` with >90% coverage goal
  - Verify TensorBoard logging produces valid event files
  - Ask the user if questions arise


- [ ] 19. Perform production training run and analysis
  - [~] 19.1 Train all three RL agents for 1000 episodes on full dataset
    - Set RL_ENABLED=True in config
    - Run full pipeline: `python main.py`
    - Monitor training logs for errors or warnings
    - Verify checkpoints saved at correct intervals
    - _Requirements: 9.3_

  - [~] 19.2 Generate final comparison results and visualizations
    - Run evaluation module to generate comparison table
    - Generate all visualization plots: training curves, model comparison, convergence analysis, confusion matrices
    - Verify all outputs created in `outputs/models/rl/` and `outputs/plots/rl/`
    - _Requirements: 10.6, 10.7_

  - [~] 19.3 Analyze convergence patterns and performance
    - Review convergence analysis for each algorithm
    - Identify convergence episodes for DQN, PPO, A3C
    - Compare final test accuracies to supervised baselines
    - Document findings: which algorithm performed best, convergence speed, training stability
    - _Requirements: 10.3, 10.4_

  - [~] 19.4 Document results and insights
    - Create technical report summarizing results
    - Document hyperparameter sensitivity observations
    - Analyze cases where RL outperforms or underperforms supervised models
    - Document practical considerations: training time, computational requirements
    - Prepare publication-ready figures and tables
    - _Requirements: 14.5, 14.6_


- [ ] 20. Final validation and Git workflow completion
  - [~] 20.1 Run complete test suite one final time
    - Run all unit tests, property tests, integration tests: `pytest tests/`
    - Run system tests with RL enabled and disabled
    - Verify >90% code coverage achieved
    - _Requirements: Testing Strategy section_

  - [~] 20.2 Validate backward compatibility thoroughly
    - Run pipeline with RL_ENABLED=False
    - Compare all outputs to baseline (before RL integration)
    - Verify supervised models produce identical results
    - Verify no RL dependencies required when RL_ENABLED=False
    - _Requirements: 16.1, 16.2, 16.3, 16.4, 16.5, 16.6_

  - [~] 20.3 Verify reproducibility with fixed random seeds
    - Train DQN agent twice with same random seed
    - Verify training histories are identical
    - Verify final model predictions are identical
    - Document random seed usage in README
    - _Requirements: 13.4_

  - [-] 20.4 Review and finalize Git commits
    - Review all commits for descriptive messages following pattern: "[RL] <component>: <change>"
    - Ensure atomic commits for each major component
    - Verify no large checkpoint files committed (check .gitignore working)
    - Verify local branch only (no remote push)
    - _Requirements: 15.2, 15.3, 15.4, 15.5_

  - [~] 20.5 Merge feature branch to main (local only)
    - Perform final validation before merge
    - Merge `feature/rl_integration` to `main` locally
    - Tag release: `v1.0.0-rl-poc`
    - Do NOT push to GitHub remote
    - _Requirements: 15.2, 15.6_


- [~] 21. Final checkpoint and research planning
  - Verify all tasks completed successfully
  - Verify all output artifacts created: models, plots, logs, comparison table, README
  - Verify feature fully integrated and backward compatible
  - Document future research directions: multi-task learning, transfer learning, attention mechanisms, real-time BCI
  - Ensure all tests pass, all checkpoints cleared
  - Ready for research publication and peer review
  - Ask the user if questions arise

## Notes

- Tasks marked with `*` are optional test-related sub-tasks that can be skipped for faster MVP
- Each implementation task references specific requirements from the requirements document for traceability
- Checkpoints ensure incremental validation at major milestones
- Property tests validate universal correctness properties using Hypothesis framework (100 iterations per property)
- Unit tests validate specific examples and edge cases
- Integration tests verify RL algorithm training on toy datasets (runtime: 2-5 minutes per algorithm)
- System tests verify end-to-end pipeline with real data (runtime: 20-30 minutes, marked as slow)
- All three RL algorithms (DQN, PPO, A3C) are implemented with rigorous testing
- Backward compatibility is strictly maintained: pipeline works identically with RL_ENABLED=False
- Git workflow uses local feature branch with atomic commits, no remote pushes until peer review complete
- Production training run (1000 episodes) is performed after all development and testing complete
- Documentation follows academic standards with mathematical notation, methodology, results interpretation


## Task Dependency Graph

```json
{
  "waves": [
    {
      "id": 0,
      "tasks": ["1", "2.1"]
    },
    {
      "id": 1,
      "tasks": ["2.2", "3.1", "3.2", "4.1", "4.2"]
    },
    {
      "id": 2,
      "tasks": ["3.3", "3.4", "3.5", "3.6", "3.7", "3.8", "4.3"]
    },
    {
      "id": 3,
      "tasks": ["3.9", "3.10", "3.11", "5.1", "5.2"]
    },
    {
      "id": 4,
      "tasks": ["5.3", "5.4", "5.5", "5.6", "6.1", "6.2"]
    },
    {
      "id": 5,
      "tasks": ["6.3", "6.4", "6.5", "6.6", "6.7", "8.1", "8.2"]
    },
    {
      "id": 6,
      "tasks": ["8.3", "8.4", "8.5", "8.6", "9.1", "9.2"]
    },
    {
      "id": 7,
      "tasks": ["9.3", "9.4", "9.5", "9.6", "10.1", "10.2"]
    },
    {
      "id": 8,
      "tasks": ["10.3", "10.4", "10.5", "10.6"]
    },
    {
      "id": 9,
      "tasks": ["11.1", "11.2"]
    },
    {
      "id": 10,
      "tasks": ["11.3", "11.4", "13.1", "13.2", "13.3"]
    },
    {
      "id": 11,
      "tasks": ["13.4", "13.5", "14.1", "14.2", "14.3", "14.4"]
    },
    {
      "id": 12,
      "tasks": ["14.5", "15.1", "15.2", "15.3", "15.4", "15.5"]
    },
    {
      "id": 13,
      "tasks": ["15.6", "16.1", "16.2", "16.3"]
    },
    {
      "id": 14,
      "tasks": ["17.1", "17.2", "17.3", "17.4", "17.5", "17.6", "17.7", "17.8"]
    },
    {
      "id": 15,
      "tasks": ["19.1"]
    },
    {
      "id": 16,
      "tasks": ["19.2", "19.3"]
    },
    {
      "id": 17,
      "tasks": ["19.4", "20.1", "20.2", "20.3"]
    },
    {
      "id": 18,
      "tasks": ["20.4", "20.5"]
    }
  ]
}
```

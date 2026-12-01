# Reinforcement Learning Framework Design & Scientific Validation

**Module Scope:** `src/rl_agent.py`, `src/rl_environment.py`, `src/rl_agents/{dqn,ppo,a2c,a3c}_agent.py`, `src/rl_training.py`, `src/rl_evaluation.py`, `src/rl_utils.py`.

---

## 1. Scientific Formulation: Contextual Bandit vs. Sequential MDP

### 1.1 Problem Structure
In subject-level resting-state EEG classification (`X` of shape `(n_subjects, n_features)`), each observation $s_t \in \mathbb{R}^{d}$ corresponds to an independent participant recording, and the agent chooses a diagnostic action $a_t \in \{0=\text{HC},\; 1=\text{PD}\}$.

Crucially, **classifying participant $t$ does not causally alter the neural state of participant $t+1$**. In the original implementation:
- `EEGEnvironment` stepped sequentially through subjects in fixed index order (`0, 1, ..., N-1`).
- `DQNAgent`, `PPOAgent`, and `A3CAgent` bootstrapped TD / GAE targets across consecutive unrelated subjects with $\gamma = 0.99$.
- This created two methodological flaws: (1) order memorization across fixed dataset indices, and (2) value-function contamination where $V(s_t)$ estimated expected rewards of *future unrelated subjects* rather than diagnostic confidence on $s_t$.

### 1.2 Corrected Formulation
1. **Shuffled Episode Ordering (`shuffle=True`):** During training, `EEGEnvironment.reset()` draws a seeded random permutation of training indices per episode so agents cannot exploit dataset order. Evaluation uses `shuffle=False` for deterministic reporting.
2. **Contextual-Bandit Mode (`bandit_mode=True`):** Enabled by default in `RL_CONFIG`. When `bandit_mode=True`:
   - `DQNAgent` uses exact immediate reward targets $y_t = r_t$ instead of cross-subject bootstrapping $r_t + \gamma \max_{a'} Q_{\text{target}}(s_{t+1}, a')$.
   - `PPOAgent` sets `next_value = 0` and episode boundary `done = True` per step in `_compute_gae()`, turning GAE into an unbiased advantage estimate $A_t = r_t - V(s_t)$.
   - `A2CAgent` computes $A_t = r_t - V(s_t)$ directly over the batch.
   - Setting `bandit_mode=False` cleanly restores multi-step discounted returns ($\gamma \in (0, 1)$) for future temporally coupled BCI epoch streams where $s_{t+1}$ genuinely follows $s_t$ from the same participant.

---

## 2. State Space, Action Space & Normalization

### 2.1 State Space
- `gymnasium.spaces.Box(low=-inf, high=inf, shape=(n_features,), dtype=float32)`
- Canonical schema (`src/config.py::FEATURES`): 7 clinical covariates (`age`, `gender`, `hand`, `MMSE`, `NAART`, `disease_duration`, `rl_deficits`) + 12 Welch spectral features (`delta`, `theta`, `alpha`, `beta`, 3 band ratios, 5 summary statistics), or the 12 EEG-only features when metadata is absent.
- **Train-to-Test Normalization Integrity:** `EEGEnvironment` fits median imputation values and `StandardScaler` parameters exclusively on `X_train` and exposes `get_normalization_state()` so `evaluate_rl_agent()` reuses training statistics rather than refitting on `X_test`.

### 2.2 Action Space & Probability Outputs
- `gymnasium.spaces.Discrete(2)`: `0` = Healthy Control (HC), `1` = Parkinson's Disease (PD).
- Every agent implements `predict_proba(state) -> np.ndarray` returning `[P(HC), P(PD)]` (actor softmax for PPO/A2C/A3C; Q-value softmax for DQN). `evaluate_rl_agent()` uses `P(PD)` for ROC-AUC computation rather than binary hard labels.

---

## 3. Reward Shaping

`EEGEnvironment` supports three deterministic reward regimes via `reward_config`:

| Mode | Formula / Weights | Research Justification |
|---|---|---|
| `symmetric` | $+1.0$ if $a = y$, $-1.0$ otherwise | Baseline 0-1 classification alignment |
| `clinical` | `tp_reward=+1.0`, `tn_reward=+1.0`, `fp_penalty=-1.0`, `fn_penalty=-2.0` | Asymmetric cost penalizing missed PD diagnoses (false negatives) more heavily than false positives |
| `balanced` | $\pm \frac{N}{2 N_c}$ per class $c \in \{0, 1\}$ | Prevents majority-class collapse under imbalanced clinical cohorts |

---

## 4. Agent Implementations & Refinements

| Agent | File | Design & Fixes Applied |
|---|---|---|
| **DQN** | `src/rl_agents/dqn_agent.py` | Replaced $O(N)$-indexed `deque` with $O(1)$ circular ring `ReplayBuffer`; wired `polyak_update` when $\tau < 1.0$; added `bandit_mode` and `predict_proba`. |
| **PPO** | `src/rl_agents/ppo_agent.py` | Removed unnecessary `retain_graph=True`; added gradient clipping (`0.5`), Schulman non-negative KL estimator $(r - 1) - \log r$, `bandit_mode`, and `predict_proba`. |
| **A2C** | `src/rl_agents/a2c_agent.py` | Added deterministic synchronous Advantage Actor-Critic with shared trunk, entropy bonus, gradient clipping, and zero multiprocessing IPC overhead. |
| **A3C** | `src/rl_agents/a3c_agent.py` | Removed unused dead `SharedAdam` class; added `predict_proba`; retained for parallel-worker experiments. |

---

## 5. Reproducibility & Experiment Tracking

- `rl_utils.set_random_seeds(seed)` now seeds Python `random`, `numpy.random`, `torch`, CUDA generators, and `cudnn.deterministic = True`.
- `rl_training.py` logs per-episode rewards, accuracies, losses, epsilon, policy entropy, and KL divergence to **TensorBoard** (`outputs/tensorboard/rl/<algo>/`), **CSV** (`outputs/logs/<algo>_episodes.csv`), and **JSON** (`outputs/models/rl/<algo>_history.json`).
- `evaluate_rl_agent()` guarantees termination even if a model call raises an exception, counting `failed_predictions` explicitly.

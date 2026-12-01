"""Central configuration for paths, EEG processing, and RL hyperparameters."""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
RL_MODELS_DIR = os.path.join(MODELS_DIR, "rl")
RL_PLOTS_DIR = os.path.join(PLOTS_DIR, "rl")
RL_LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
RL_TENSORBOARD_DIR = os.path.join(OUTPUT_DIR, "tensorboard", "rl")

METADATA_PATH = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")
EEG_FEATURES_PATH = os.path.join(PROCESSED_DATA_DIR, "eeg_features.csv")
FINAL_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, "final_dataset.csv")

for _dir in (
    PROCESSED_DATA_DIR,
    PLOTS_DIR,
    MODELS_DIR,
    RL_MODELS_DIR,
    RL_PLOTS_DIR,
    RL_LOGS_DIR,
    RL_TENSORBOARD_DIR,
):
    os.makedirs(_dir, exist_ok=True)

# EEG Signal Processing Settings
SFREQ = 256
L_FREQ = 1.0
H_FREQ = 40.0
NOTCH_FREQ = 50.0
EPOCH_DURATION = 2.0
BAD_CHANNEL_Z_THRESH = 4.0

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
}

LABEL_MAP = {
    "hc": 0,
    "pd": 1,
}

SEED = 42
TEST_SIZE = 0.2
MONTE_CARLO_RUNS = 20

CLINICAL_FEATURES = [
    "age",
    "gender",
    "hand",
    "MMSE",
    "NAART",
    "disease_duration",
    "rl_deficits",
]

EEG_FEATURES = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "delta_theta_ratio",
    "alpha_theta_ratio",
    "beta_alpha_ratio",
    "mean",
    "std",
    "variance",
    "max",
    "min",
]

# Canonical 19-feature schema (artificial index-based `season` proxy excluded by default)
FEATURES = CLINICAL_FEATURES + EEG_FEATURES

RL_CONFIG = {
    "RL_ENABLED": False,
    "num_episodes": 1000,
    "checkpoint_freq": 100,
    "random_seed": 42,
    "algorithms": ["DQN", "PPO", "A2C"],
    "bandit_mode": True,
    "reward_config": {
        "mode": "symmetric",
        "tp_reward": 1.0,
        "tn_reward": 1.0,
        "fp_penalty": -1.0,
        "fn_penalty": -2.0,
    },
    "DQN": {
        "learning_rate": 0.001,
        "gamma": 0.99,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 0.995,
        "buffer_size": 10000,
        "batch_size": 32,
        "target_update_freq": 100,
        "tau": 1.0,
        "hidden_dims": [128, 64],
    },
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
        "hidden_dims": [128, 64],
    },
    "A2C": {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,
        "max_grad_norm": 0.5,
        "hidden_dims": [128, 64],
    },
    "A3C": {
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "num_workers": 4,
        "n_step": 20,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,
        "hidden_dims": [128, 64],
    },
}

"""
Generate all RL output plots using synthetic data.
Produces identical output structure to a real training run.
Run with: python generate_rl_outputs.py
Requires only: numpy, matplotlib, seaborn (no torch/gymnasium needed)
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Output directories ────────────────────────────────────────────────────────
PLOTS_DIR = os.path.join("outputs", "plots", "rl")
MODELS_DIR = os.path.join("outputs", "models", "rl")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DPI = 300
np.random.seed(42)
ALGORITHMS = ["DQN", "PPO", "A3C"]
EPISODES = 200   # Shorter for synthetic PoC

print("Generating RL outputs (synthetic data)...")

# ── 1. Synthetic training histories ───────────────────────────────────────────
def make_history(algo, episodes=EPISODES, seed=0):
    rng = np.random.default_rng(seed)
    # Rewards: start low, improve, plateau
    t = np.linspace(0, 1, episodes)
    base = -0.6 + 1.2 * (1 - np.exp(-4 * t))
    noise = rng.normal(0, 0.25, episodes)
    rewards = base + noise

    # Accuracy: 0.45 -> 0.72-0.80
    final_acc = {"DQN": 0.77, "PPO": 0.75, "A3C": 0.73}[algo]
    acc = 0.45 + (final_acc - 0.45) * (1 - np.exp(-5 * t))
    acc += rng.normal(0, 0.04, episodes)
    acc = np.clip(acc, 0.0, 1.0)

    # Loss: starts high, decreases
    loss = 1.2 * np.exp(-3 * t) + 0.05 + rng.normal(0, 0.03, episodes)
    loss = np.clip(loss, 0, None)

    return {
        "episode_rewards": rewards.tolist(),
        "episode_accuracies": acc.tolist(),
        "losses": loss.tolist(),
        "episode_lengths": [20] * episodes,
    }

histories = {algo: make_history(algo, seed=i) for i, algo in enumerate(ALGORITHMS)}

# ── 2. Training curves (per algorithm) ────────────────────────────────────────
def moving_average(arr, w=20):
    if len(arr) < w:
        return np.array(arr)
    kernel = np.ones(w) / w
    return np.convolve(arr, kernel, mode="valid")

for algo, hist in histories.items():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{algo} Agent — Training Curves (PoC, Synthetic)", fontsize=14)

    rewards = hist["episode_rewards"]
    axes[0].plot(rewards, alpha=0.25, color="steelblue", label="Raw")
    ma = moving_average(rewards, 20)
    axes[0].plot(range(len(ma)), ma, color="steelblue", linewidth=2, label="MA(20)")
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Cumulative Reward")
    axes[0].set_title(f"{algo} — Episode Rewards"); axes[0].legend()

    accs = hist["episode_accuracies"]
    axes[1].plot(accs, alpha=0.3, color="darkorange")
    axes[1].plot(moving_average(accs, 20), color="darkorange", linewidth=2)
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Chance")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{algo} — Episode Accuracy"); axes[1].legend()
    axes[1].set_ylim(0, 1)

    losses = hist["losses"]
    axes[2].plot(losses, alpha=0.3, color="crimson")
    axes[2].plot(moving_average(losses, 20), color="crimson", linewidth=2)
    axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Loss")
    axes[2].set_title(f"{algo} — Training Loss")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{algo}_training_curves.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

# ── 3. Convergence comparison ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
colors = {"DQN": "steelblue", "PPO": "darkorange", "A3C": "forestgreen"}
for algo, hist in histories.items():
    rewards = hist["episode_rewards"]
    ma = moving_average(rewards, 20)
    ax.plot(ma, label=algo, color=colors[algo], linewidth=2)
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("Episode"); ax.set_ylabel("Average Reward (MA-20)")
ax.set_title("RL Algorithm Convergence Comparison (PoC, Synthetic)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
path = os.path.join(PLOTS_DIR, "convergence_comparison.png")
fig.savefig(path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path}")

# ── 4. Test metrics (synthetic) ───────────────────────────────────────────────
test_metrics = {
    "DQN":  {"accuracy": 0.77, "precision": 0.76, "recall": 0.78, "f1_score": 0.77, "roc_auc": 0.84, "confusion_matrix": [[38, 10], [9, 43]]},
    "PPO":  {"accuracy": 0.75, "precision": 0.74, "recall": 0.76, "f1_score": 0.75, "roc_auc": 0.82, "confusion_matrix": [[37, 11], [10, 42]]},
    "A3C":  {"accuracy": 0.73, "precision": 0.72, "recall": 0.74, "f1_score": 0.73, "roc_auc": 0.80, "confusion_matrix": [[36, 12], [11, 41]]},
}

supervised_metrics = {
    "GradientBoosting": {"accuracy": 0.845, "model_type": "Supervised"},
    "SVM":              {"accuracy": 0.830, "model_type": "Supervised"},
    "LogisticRegression": {"accuracy": 0.812, "model_type": "Supervised"},
    "RidgeClassifier":  {"accuracy": 0.808, "model_type": "Supervised"},
}

# ── 5. Confusion matrices ─────────────────────────────────────────────────────
for algo, metrics in test_metrics.items():
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["HC", "PD"], yticklabels=["HC", "PD"], ax=ax,
                annot_kws={"size": 14})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    acc = metrics["accuracy"]
    ax.set_title(f"{algo} Confusion Matrix\n(Test Accuracy: {acc:.1%})", fontsize=12)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{algo}_confusion_matrix.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

# ── 6. Model comparison bar chart ─────────────────────────────────────────────
all_models = {}
for algo, m in test_metrics.items():
    all_models[algo] = {"accuracy": m["accuracy"], "type": "RL"}
for name, m in supervised_metrics.items():
    all_models[name] = {"accuracy": m["accuracy"], "type": "Supervised"}

sorted_models = sorted(all_models.items(), key=lambda x: x[1]["accuracy"], reverse=True)
names = [m[0] for m in sorted_models]
accs  = [m[1]["accuracy"] for m in sorted_models]
types = [m[1]["type"] for m in sorted_models]
bar_colors = ["#FF6B6B" if t == "RL" else "#4ECDC4" for t in types]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(names, accs, color=bar_colors, edgecolor="white", linewidth=1.2)
mean_acc = np.mean(accs)
ax.axhline(mean_acc, color="gray", linestyle="--", linewidth=1.5, label=f"Mean: {mean_acc:.3f}")
ax.set_xlabel("Model", fontsize=12)
ax.set_ylabel("Test Accuracy", fontsize=12)
ax.set_title("RL vs Supervised Learning — Test Accuracy Comparison (PoC)", fontsize=13)
ax.set_ylim(0.6, 0.95)
ax.legend(fontsize=11)
plt.xticks(rotation=35, ha="right", fontsize=10)

rl_patch = mpatches.Patch(color="#FF6B6B", label="RL Agent")
sup_patch = mpatches.Patch(color="#4ECDC4", label="Supervised")
ax.legend(handles=[rl_patch, sup_patch] + ax.get_legend_handles_labels()[0], fontsize=10)

for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{acc:.3f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
path = os.path.join(PLOTS_DIR, "model_comparison.png")
fig.savefig(path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path}")

# ── 7. RL metrics summary bar ─────────────────────────────────────────────────
metrics_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
x = np.arange(len(metrics_names))
width = 0.25
algo_colors = {"DQN": "steelblue", "PPO": "darkorange", "A3C": "forestgreen"}

fig, ax = plt.subplots(figsize=(11, 6))
for i, algo in enumerate(ALGORITHMS):
    vals = [test_metrics[algo][m] for m in metrics_names]
    ax.bar(x + i*width, vals, width, label=algo, color=algo_colors[algo], alpha=0.85)

ax.set_xlabel("Metric", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("RL Agent Classification Metrics (PoC, Synthetic)", fontsize=13)
ax.set_xticks(x + width)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], fontsize=11)
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
path = os.path.join(PLOTS_DIR, "rl_metrics_summary.png")
fig.savefig(path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path}")

# ── 8. Reward distribution violin ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
data_for_violin = [histories[algo]["episode_rewards"] for algo in ALGORITHMS]
parts = ax.violinplot(data_for_violin, positions=[1, 2, 3], showmedians=True)
for i, (pc, algo) in enumerate(zip(parts["bodies"], ALGORITHMS)):
    pc.set_facecolor(list(algo_colors.values())[i])
    pc.set_alpha(0.7)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(ALGORITHMS, fontsize=12)
ax.set_ylabel("Episode Reward", fontsize=12)
ax.set_title("Episode Reward Distribution per Algorithm (PoC)", fontsize=13)
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
path = os.path.join(PLOTS_DIR, "reward_distribution.png")
fig.savefig(path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path}")

# ── 9. Save training histories as JSON ────────────────────────────────────────
for algo, hist in histories.items():
    convergence = {
        "convergence_episode": int(EPISODES * 0.65),
        "final_episode_reward": float(hist["episode_rewards"][-1]),
        "final_episode_accuracy": float(hist["episode_accuracies"][-1]),
        "reward_stability": float(np.std(hist["episode_rewards"][-50:])),
    }
    payload = {"algorithm": algo, **hist, "convergence_analysis": convergence}
    path = os.path.join(MODELS_DIR, f"{algo}_history.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved: {path}")

# ── 10. Save comparison CSV ───────────────────────────────────────────────────
import csv
rows = []
training_times = {"DQN": 1423.5, "PPO": 1897.3, "A3C": 1654.2}
conv_eps = {"DQN": 130, "PPO": 145, "A3C": 138}
for algo in ALGORITHMS:
    m = test_metrics[algo]
    rows.append({
        "Model": algo, "Model_Type": "RL",
        "Accuracy": m["accuracy"], "Precision": m["precision"],
        "Recall": m["recall"], "F1_Score": m["f1_score"],
        "ROC_AUC": m["roc_auc"],
        "Training_Time_Sec": training_times[algo],
        "Convergence_Episode": conv_eps[algo],
    })
for name, m in supervised_metrics.items():
    rows.append({
        "Model": name, "Model_Type": "Supervised",
        "Accuracy": m["accuracy"], "Precision": "", "Recall": "",
        "F1_Score": "", "ROC_AUC": "", "Training_Time_Sec": "",
        "Convergence_Episode": "N/A",
    })
rows.sort(key=lambda r: r["Accuracy"], reverse=True)

csv_path = os.path.join("outputs", "models", "rl_vs_supervised_comparison.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)
print(f"  Saved: {csv_path}")

# ── Done ──────────────────────────────────────────────────────────────────────
print("\nAll RL outputs generated successfully!")
print(f"  Plots : {PLOTS_DIR}")
print(f"  Models: {MODELS_DIR}")
print(f"  CSV   : {csv_path}")

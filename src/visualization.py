"""Dataset and supervised model visualization utilities."""

from __future__ import annotations

import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import FINAL_DATASET_PATH, MODELS_DIR, PLOTS_DIR
from train import resolve_label_column

logger = logging.getLogger(__name__)
os.makedirs(PLOTS_DIR, exist_ok=True)


def save_plot(name: str, plots_dir: str = PLOTS_DIR) -> None:
    """Save current matplotlib figure to `plots_dir` and close it."""
    os.makedirs(plots_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, name))
    plt.close()


def dataset_visualizations(df: pd.DataFrame, plots_dir: str = PLOTS_DIR) -> None:
    """Generate distributional, correlation, and PCA plots for the merged dataset."""
    logger.info("Generating dataset visualizations...")

    if "label" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x="label")
        plt.title("Parkinson vs Healthy")
        save_plot("label_distribution.png", plots_dir)

    if "gender" in df.columns and "label" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x="gender", hue="label")
        plt.title("Gender vs Label")
        save_plot("gender_vs_label.png", plots_dir)

    if "season" in df.columns and "label" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(data=df, x="season", hue="label")
        plt.title("Season vs Label")
        save_plot("season_vs_label.png", plots_dir)

    numeric_features = [
        "age", "MMSE", "NAART", "disease_duration",
        "delta", "theta", "alpha", "beta",
    ]
    for feature in numeric_features:
        if feature in df.columns and "label" in df.columns:
            plt.figure(figsize=(6, 4))
            sns.histplot(data=df, x=feature, hue="label", kde=True)
            plt.title(feature)
            save_plot(f"{feature}_hist.png", plots_dir)

    eeg_features = [
        "delta", "theta", "alpha", "beta",
        "delta_theta_ratio", "alpha_theta_ratio", "beta_alpha_ratio",
    ]
    for feature in eeg_features:
        if feature in df.columns and "label" in df.columns:
            plt.figure(figsize=(6, 4))
            sns.boxplot(x="label", y=feature, data=df)
            plt.title(feature)
            save_plot(f"{feature}_box.png", plots_dir)

            plt.figure(figsize=(6, 4))
            sns.violinplot(x="label", y=feature, data=df)
            plt.title(feature)
            save_plot(f"{feature}_violin.png", plots_dir)

    plt.figure(figsize=(14, 10))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    save_plot("correlation_heatmap.png", plots_dir)

    pair_cols = [c for c in ["age", "MMSE", "delta", "theta", "alpha", "beta", "label"] if c in df.columns]
    if len(pair_cols) > 3 and "label" in pair_cols:
        sns.pairplot(df[pair_cols], hue="label")
        plt.savefig(os.path.join(plots_dir, "pairplot.png"))
        plt.close()

    excluded = {"participant_id", "file", "notes", "season_name", "label"}
    features = [c for c in df.columns if c not in excluded]
    if features and "label" in df.columns:
        X = df[features].fillna(0)
        X_scaled = StandardScaler().fit_transform(X)
        comps = PCA(n_components=2).fit_transform(X_scaled)
        pca_df = pd.DataFrame({"PC1": comps[:, 0], "PC2": comps[:, 1], "label": df["label"]})
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="label")
        plt.title("PCA Projection")
        save_plot("pca_2d.png", plots_dir)


def model_visualizations(
    models_dir: str = MODELS_DIR,
    plots_dir: str = PLOTS_DIR,
) -> None:
    """Generate bar charts comparing supervised model accuracy and generalization gap."""
    file_path = os.path.join(models_dir, "model_comparison.csv")
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    for col, title, fname in [
        ("Train Accuracy", "Training Accuracy", "train_accuracy.png"),
        ("Test Accuracy", "Test Accuracy", "test_accuracy.png"),
        ("Gap", "Generalization Gap", "generalization_gap.png"),
    ]:
        if col in df.columns:
            plt.figure(figsize=(8, 5))
            sns.barplot(x="Model", y=col, data=df)
            plt.xticks(rotation=30)
            plt.title(title)
            save_plot(fname, plots_dir)

    monte_path = os.path.join(models_dir, "monte_carlo_results.csv")
    if os.path.exists(monte_path):
        monte = pd.read_csv(monte_path)
        plt.figure(figsize=(8, 5))
        sns.barplot(x="Model", y="Test Accuracy", data=monte)
        plt.xticks(rotation=30)
        plt.title("Monte Carlo Accuracy")
        save_plot("monte_carlo_accuracy.png", plots_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = resolve_label_column(pd.read_csv(FINAL_DATASET_PATH))
    dataset_visualizations(df)
    model_visualizations()
    logger.info("Visualization complete. Plots saved in %s", PLOTS_DIR)

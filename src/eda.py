"""Exploratory Data Analysis (EDA) plotting script for participant metadata."""

from __future__ import annotations

import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import METADATA_PATH, PLOTS_DIR

logger = logging.getLogger(__name__)


def run_eda(
    data_path: str = METADATA_PATH,
    output_dir: str = PLOTS_DIR,
) -> None:
    """Generate baseline EDA plots from processed metadata."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    logger.info("Loaded metadata shape=%s columns=%s", df.shape, df.columns.tolist())

    if "label" in df.columns:
        plt.figure()
        sns.countplot(x="label", data=df)
        plt.title("Parkinson vs Healthy Control Distribution")
        plt.savefig(os.path.join(output_dir, "label_distribution.png"))
        plt.close()

    if "gender" in df.columns and "label" in df.columns:
        plt.figure()
        sns.countplot(x="gender", hue="label", data=df)
        plt.title("Gender vs Disease Label")
        plt.savefig(os.path.join(output_dir, "gender_vs_label.png"))
        plt.close()

    if "age" in df.columns and "label" in df.columns:
        plt.figure()
        sns.histplot(data=df, x="age", hue="label", kde=True, bins=20)
        plt.title("Age Distribution by Disease Status")
        plt.savefig(os.path.join(output_dir, "age_distribution.png"))
        plt.close()

    mmse_col = "MMSE" if "MMSE" in df.columns else ("mmse" if "mmse" in df.columns else None)
    if mmse_col and "age" in df.columns and "label" in df.columns:
        plt.figure()
        sns.scatterplot(x="age", y=mmse_col, hue="label", data=df)
        plt.title("Age vs Cognitive Score (MMSE)")
        plt.savefig(os.path.join(output_dir, "age_vs_mmse.png"))
        plt.close()

    plt.figure(figsize=(10, 6))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=False, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close()

    for col in ("age", "gender", "season"):
        if col in df.columns and "label" in df.columns:
            plt.figure()
            sns.boxplot(x="label", y=col, data=df)
            plt.title(f"{col} Distribution by Label")
            plt.savefig(os.path.join(output_dir, f"{col}_boxplot.png"))
            plt.close()

    sample_cols = [c for c in ("age", "gender", "season", "label") if c in df.columns]
    if len(sample_cols) >= 3 and "label" in sample_cols:
        sns.pairplot(df[sample_cols], hue="label")
        plt.savefig(os.path.join(output_dir, "pairplot.png"))
        plt.close()

    logger.info("EDA complete — plots saved to %s", output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_eda()

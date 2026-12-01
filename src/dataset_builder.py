"""Participant metadata ingestion and encoding for the Parkinson's EEG dataset."""

from __future__ import annotations

import logging
import os

import pandas as pd

from config import METADATA_PATH, RAW_DATA_DIR

logger = logging.getLogger(__name__)


def encode_rl_deficits(value: str) -> int:
    """Encode lateralized motor/RL deficit descriptions as discrete codes."""
    if value in ("unknown", "n/a"):
        return 0
    if "left" in value or " l" in value:
        return 1
    if "right" in value or " r" in value:
        return 2
    return 3


def build_metadata(
    raw_dir: str = RAW_DATA_DIR,
    output_path: str = METADATA_PATH,
) -> pd.DataFrame:
    """Load `participants.tsv`, encode clinical covariates, and save CSV."""
    file_path = os.path.join(raw_dir, "participants.tsv")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Participants metadata not found: {file_path}")

    df = pd.read_csv(file_path, sep="\t")

    df["label"] = df["participant_id"].apply(
        lambda x: 1 if "pd" in str(x).lower() else 0
    )

    if "gender" in df.columns:
        df["gender"] = df["gender"].astype(str).str.lower().map({"m": 0, "f": 1})

    if "hand" in df.columns:
        df["hand"] = df["hand"].astype(str).str.lower().map({"r": 0, "l": 1})

    for col in ("age", "MMSE", "NAART", "disease_duration"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "rl_deficits" in df.columns:
        df["rl_deficits"] = (
            df["rl_deficits"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .apply(encode_rl_deficits)
        )

    season_map = {0: "winter", 1: "spring", 2: "summer", 3: "monsoon"}
    df["season_name"] = (df.index % 4).map(season_map)
    season_encoding = {"winter": 0, "spring": 1, "summer": 2, "monsoon": 3}
    df["season"] = df["season_name"].map(season_encoding)

    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    object_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        df[col] = df[col].fillna("unknown")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info("Metadata saved to %s (shape=%s)", output_path, df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_metadata()

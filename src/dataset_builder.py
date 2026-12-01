"""Participant metadata ingestion, label parsing, and validation."""

from __future__ import annotations

import logging
import os

import pandas as pd

from config import METADATA_PATH, RAW_DATA_DIR
from validation import validate_metadata_df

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


def parse_participant_label(participant_id: object) -> int:
    """Infer binary PD (1) vs HC (0) label from participant identifier."""
    pid = str(participant_id).lower()
    if "pd" in pid:
        return 1
    if "hc" in pid or "ctl" in pid or "control" in pid:
        return 0
    raise ValueError(f"Cannot unambiguously infer PD/HC label from participant_id='{participant_id}'.")


def build_metadata(
    raw_dir: str = RAW_DATA_DIR,
    output_path: str = METADATA_PATH,
    impute: bool = False,
    include_season_proxy: bool = False,
) -> pd.DataFrame:
    """Load `participants.tsv`, encode clinical covariates, validate, and save CSV.

    Parameters
    ----------
    raw_dir : str
        Directory containing `participants.tsv`.
    output_path : str
        Output CSV path.
    impute : bool, default False
        If False (recommended), preserve missing numeric values so imputation
        can be fit exclusively on training folds without data leakage.
    include_season_proxy : bool, default False
        Legacy artificial `index % 4` covariate; disabled by default due to
        lack of clinical/physical justification.
    """
    file_path = os.path.join(raw_dir, "participants.tsv")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Participants metadata not found: {file_path}")

    df = pd.read_csv(file_path, sep="\t")
    if "participant_id" not in df.columns:
        raise ValueError("participants.tsv missing required column 'participant_id'.")

    df["label"] = df["participant_id"].apply(parse_participant_label)

    if "gender" in df.columns:
        df["gender"] = df["gender"].astype(str).str.strip().str.lower().map({"m": 0, "f": 1})

    if "hand" in df.columns:
        df["hand"] = df["hand"].astype(str).str.strip().str.lower().map({"r": 0, "l": 1})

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

    if include_season_proxy:
        season_map = {0: "winter", 1: "spring", 2: "summer", 3: "monsoon"}
        df["season_name"] = (df.index % 4).map(season_map)
        season_encoding = {"winter": 0, "spring": 1, "summer": 2, "monsoon": 3}
        df["season"] = df["season_name"].map(season_encoding)

    if impute:
        numeric_cols = df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            if col != "label":
                df[col] = df[col].fillna(df[col].median())

        object_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in object_cols:
            df[col] = df[col].fillna("unknown")

    validate_metadata_df(df)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info("Metadata saved to %s (shape=%s)", output_path, df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_metadata()

"""
data_preprocessing.py
---------------------
Data loading, cleaning, and feature scaling utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List


def load_data(path: str) -> pd.DataFrame:
    """
    Load a CSV dataset into a DataFrame.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(path)
    print(f"[load_data] Loaded {df.shape[0]} rows × {df.shape[1]} columns from {path}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
      1. Drop exact duplicate rows
      2. Drop rows missing critical columns (track_name, artist)
      3. Fill missing numerical values with column medians
      4. Coerce numerical columns to correct dtypes

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    initial_len = len(df)
    df = df.copy()

    # 1. Rename Kaggle columns if present
    rename_map = {"artists": "artist", "track_genre": "genre"}
    df.rename(columns=rename_map, inplace=True)

    # 1b. Remove exact duplicates
    df.drop_duplicates(inplace=True)
    dupes_removed = initial_len - len(df)

    # 2. Drop rows without track_name or artist
    df.dropna(subset=["track_name", "artist"], inplace=True)

    # 3. Identify numerical columns and fill NaNs with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)

    # 4. Ensure proper dtypes
    if "popularity" in df.columns:
        df["popularity"] = df["popularity"].astype(int)
    if "duration_ms" in df.columns:
        df["duration_ms"] = df["duration_ms"].astype(int)

    print(f"[clean_data] {dupes_removed} duplicates removed. "
          f"Final shape: {df.shape[0]} × {df.shape[1]}")
    return df.reset_index(drop=True)


# Default audio features used throughout the project
AUDIO_FEATURES: List[str] = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]


def scale_features(
    df: pd.DataFrame,
    feature_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """
    Apply Min-Max scaling to the specified feature columns.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.
    feature_cols : list[str] | None
        Columns to scale. Defaults to AUDIO_FEATURES.

    Returns
    -------
    (pd.DataFrame, MinMaxScaler)
        DataFrame with scaled features and the fitted scaler.
    """
    if feature_cols is None:
        feature_cols = AUDIO_FEATURES

    scaler = MinMaxScaler()
    df_out = df.copy()
    df_out[feature_cols] = scaler.fit_transform(df[feature_cols])

    print(f"[scale_features] Scaled {len(feature_cols)} features with MinMaxScaler")
    return df_out, scaler

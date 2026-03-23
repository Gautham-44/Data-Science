"""
recommender.py
--------------
Content-based song recommendation using cosine similarity via NearestNeighbors.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from typing import List


def build_similarity_model(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> NearestNeighbors:
    """
    Fit a NearestNeighbors model over the given features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with scaled feature columns.
    feature_cols : list[str]
        Columns to use for similarity computation.

    Returns
    -------
    NearestNeighbors
        Fitted model.
    """
    X = df[feature_cols].values
    model = NearestNeighbors(n_neighbors=20, metric="cosine", algorithm="brute")
    model.fit(X)
    print(f"[recommender] Fitted NearestNeighbors model on {X.shape[0]} tracks")
    return model


def recommend_songs(
    song_name: str,
    df: pd.DataFrame,
    df_scaled: pd.DataFrame,
    model: NearestNeighbors,
    feature_cols: List[str],
    n: int = 5,
) -> pd.DataFrame:
    """
    Return the top-N most similar songs to the given track.

    Parameters
    ----------
    song_name : str
        Name of the query song.
    df : pd.DataFrame
        Full original DataFrame.
    df_scaled : pd.DataFrame
        Scaled DataFrame.
    model : NearestNeighbors
        Fitted model.
    feature_cols : list[str]
        Features.
    n : int
        Number of recommendations.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: track_name, artist, genre, similarity_score.
    """
    matches = df[df["track_name"].str.lower() == song_name.strip().lower()]
    if matches.empty:
        raise ValueError(
            f"Song '{song_name}' not found. "
            f"Available example: '{df['track_name'].iloc[0]}'"
        )

    idx = matches.index[0]
    query_features = df_scaled.loc[idx, feature_cols].values.reshape(1, -1)
    
    distances, indices = model.kneighbors(query_features, n_neighbors=n+1)
    
    distances = distances[0]
    indices = indices[0]
    
    valid_mask = indices != idx
    indices = indices[valid_mask][:n]
    distances = distances[valid_mask][:n]
    
    scores = [round(1.0 - d, 4) for d in distances]
    
    result = df.loc[indices, ["track_name", "artist", "genre"]].copy()
    result["similarity_score"] = scores
    result = result.reset_index(drop=True)
    return result


def search_songs(query: str, df: pd.DataFrame, max_results: int = 10) -> pd.DataFrame:
    """Search for songs by partial name match."""
    mask = df["track_name"].str.lower().str.contains(query.strip().lower(), na=False)
    return df.loc[mask, ["track_name", "artist", "genre"]].head(max_results)

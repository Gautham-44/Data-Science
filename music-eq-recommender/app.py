"""
app.py
------
Streamlit dashboard for the Music EQ Recommender System.

Launch with:
    streamlit run app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Ensure project root is on path ────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_preprocessing import load_data, clean_data, scale_features, AUDIO_FEATURES
from src.eda import (
    plot_genre_distribution,
    plot_feature_histograms,
    plot_correlation_heatmap,
    plot_energy_vs_danceability,
)
from src.model import find_optimal_k, train_kmeans, evaluate_clustering, plot_clusters_2d
from src.recommender import build_similarity_model, recommend_songs
from src.eq_engine import generate_eq_settings, plot_eq_curve, get_eq_description, EQ_BANDS

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎵 Music EQ Recommender",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; }
    .main-header p  { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: white;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .metric-card h4 { margin: 0 0 0.3rem; color: #a78bfa; font-size: 0.85rem; }
    .metric-card p  { margin: 0; font-size: 1.3rem; font-weight: 700; }

    /* EQ bar styling */
    .eq-band {
        display: inline-block;
        text-align: center;
        padding: 0.4rem 0.7rem;
        margin: 0.2rem;
        border-radius: 8px;
        font-weight: 600;
        min-width: 70px;
    }
    .eq-positive { background: rgba(42, 157, 143, 0.2); color: #2A9D8F; border: 1px solid #2A9D8F; }
    .eq-negative { background: rgba(231, 111, 81, 0.2); color: #E76F51; border: 1px solid #E76F51; }
    .eq-zero     { background: rgba(108, 117, 125, 0.2); color: #6C757D; border: 1px solid #6C757D; }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    [data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING & CACHING
# ══════════════════════════════════════════════════════════════════════════════

DATA_PATH = os.path.join(ROOT, "data", "kaggle_dataset.csv")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")


@st.cache_data(show_spinner=False)
def load_and_process():
    """Load, clean, scale data and build all models. Cached across reruns."""
    df_raw = load_data(DATA_PATH)
    df_clean = clean_data(df_raw)

    # Keep original values for EQ engine (needs unscaled features)
    df_original = df_clean.copy()

    # Scale for ML
    df_scaled, scaler = scale_features(df_clean, AUDIO_FEATURES)

    # Clustering
    X = df_scaled[AUDIO_FEATURES].values
    best_k, elbow_info = find_optimal_k(X, range(2, 11), save_dir=OUTPUTS_DIR)
    model, labels = train_kmeans(X, best_k)
    sil_score = evaluate_clustering(X, labels)
    df_scaled["cluster"] = labels
    df_original["cluster"] = labels

    # Recommendation
    model_nn = build_similarity_model(df_scaled, AUDIO_FEATURES)

    # EDA plots (save to outputs/)
    plot_genre_distribution(df_original, OUTPUTS_DIR)
    plot_feature_histograms(df_original, save_dir=OUTPUTS_DIR)
    plot_correlation_heatmap(df_original, OUTPUTS_DIR)
    plot_energy_vs_danceability(df_scaled, labels, OUTPUTS_DIR)
    plot_clusters_2d(df_scaled, labels, save_dir=OUTPUTS_DIR)

    return df_original, df_scaled, model_nn, best_k, sil_score, elbow_info


# Load everything
df_original, df_scaled, model_nn, best_k, sil_score, elbow_info = load_and_process()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🎧 Music EQ Recommender")
    st.markdown("---")

    # Song selector
    song_list = sorted(df_original["track_name"].unique().tolist())
    selected_song = st.selectbox(
        "🔍 Select a Song",
        options=song_list,
        index=0,
        help="Choose a song to get recommendations and EQ settings",
    )

    st.markdown("---")
    num_recs = st.slider("Number of Recommendations", 3, 10, 5)

    st.markdown("---")
    st.markdown("### 📊 Dataset Stats")
    st.markdown(f"**Tracks:** {len(df_original):,}")
    st.markdown(f"**Genres:** {df_original['genre'].nunique()}")
    st.markdown(f"**Artists:** {df_original['artist'].nunique()}")
    st.markdown(f"**Clusters:** {best_k}")
    st.markdown(f"**Silhouette:** {sil_score:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="main-header">
    <h1>🎵 AI-Powered Music Analysis & EQ Recommender</h1>
    <p>Analyze audio features · Discover similar songs · Get personalized EQ settings</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_main, tab_eda, tab_clusters = st.tabs(["🎧 Song Analysis", "📊 EDA Visualizations", "🔬 Clustering"])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1: Song Analysis
# ──────────────────────────────────────────────────────────────────────────────
with tab_main:
    song_row = df_original[df_original["track_name"] == selected_song].iloc[0]

    # ── Song info header ──────────────────────────────────────────────────
    col_info, col_space = st.columns([3, 1])
    with col_info:
        st.markdown(f"### 🎵 {song_row['track_name']}")
        st.markdown(f"**Artist:** {song_row['artist']}  ·  **Genre:** {song_row['genre']}  ·  "
                    f"**Cluster:** {song_row['cluster']}")

    st.markdown("---")

    # ── Audio features ────────────────────────────────────────────────────
    st.markdown("#### 🎚️ Audio Features")
    feat_cols = st.columns(5)
    display_features = [
        ("Energy", "energy", "⚡"),
        ("Danceability", "danceability", "💃"),
        ("Valence", "valence", "😊"),
        ("Acousticness", "acousticness", "🎸"),
        ("Tempo", "tempo", "🥁"),
    ]
    for col, (label, key, icon) in zip(feat_cols, display_features):
        val = song_row[key]
        display_val = f"{val:.0f} BPM" if key == "tempo" else f"{val:.2f}"
        col.markdown(
            f'<div class="metric-card"><h4>{icon} {label}</h4><p>{display_val}</p></div>',
            unsafe_allow_html=True,
        )

    feat_cols2 = st.columns(5)
    display_features2 = [
        ("Loudness", "loudness", "🔊"),
        ("Speechiness", "speechiness", "🗣️"),
        ("Instrumentalness", "instrumentalness", "🎹"),
        ("Liveness", "liveness", "🎤"),
        ("Popularity", "popularity", "⭐"),
    ]
    for col, (label, key, icon) in zip(feat_cols2, display_features2):
        val = song_row[key]
        if key == "loudness":
            display_val = f"{val:.1f} dB"
        elif key == "popularity":
            display_val = f"{int(val)}/100"
        else:
            display_val = f"{val:.3f}"
        col.markdown(
            f'<div class="metric-card"><h4>{icon} {label}</h4><p>{display_val}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.markdown("---")

    # ── EQ Settings ───────────────────────────────────────────────────────
    col_eq, col_chart = st.columns([2, 3])

    eq_settings = generate_eq_settings(song_row.to_dict())
    eq_desc = get_eq_description(eq_settings)

    with col_eq:
        st.markdown("#### 🎛️ Recommended EQ Settings")
        st.caption(eq_desc)

        # Table
        eq_df = pd.DataFrame({
            "Band": list(eq_settings.keys()),
            "Gain (dB)": [f"{v:+.1f}" for v in eq_settings.values()],
        })
        st.dataframe(eq_df, use_container_width=True, hide_index=True)

        # Inline badges
        badges_html = ""
        for band, gain in eq_settings.items():
            css_class = "eq-positive" if gain > 0 else ("eq-negative" if gain < 0 else "eq-zero")
            badges_html += f'<span class="eq-band {css_class}">{band}<br>{gain:+.1f} dB</span>'
        st.markdown(badges_html, unsafe_allow_html=True)

    with col_chart:
        st.markdown("#### 📈 EQ Curve")
        fig = plot_eq_curve(eq_settings, song_row["track_name"])
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # ── Recommendations ───────────────────────────────────────────────────
    st.markdown("#### 🎶 Similar Songs")
    try:
        recs = recommend_songs(selected_song, df_original, df_scaled, model_nn, AUDIO_FEATURES, n=num_recs)
        # Add EQ hints for recommended songs too
        rec_eq_descs = []
        for _, row in recs.iterrows():
            song_data = df_original[df_original["track_name"] == row["track_name"]].iloc[0]
            eq = generate_eq_settings(song_data.to_dict())
            rec_eq_descs.append(get_eq_description(eq))
        recs["eq_profile"] = rec_eq_descs
        recs.columns = ["Track", "Artist", "Genre", "Similarity", "EQ Profile"]
        st.dataframe(recs, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Could not generate recommendations: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2: EDA
# ──────────────────────────────────────────────────────────────────────────────
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis")
    st.markdown("All plots are auto-generated from the dataset and saved to the `outputs/` directory.")

    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        st.markdown("#### Genre Distribution")
        img_path = os.path.join(OUTPUTS_DIR, "genre_distribution.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

        st.markdown("#### Correlation Heatmap")
        img_path = os.path.join(OUTPUTS_DIR, "correlation_heatmap.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    with eda_col2:
        st.markdown("#### Audio Feature Distributions")
        img_path = os.path.join(OUTPUTS_DIR, "feature_histograms.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

        st.markdown("#### Energy vs Danceability")
        img_path = os.path.join(OUTPUTS_DIR, "energy_vs_danceability.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3: Clustering
# ──────────────────────────────────────────────────────────────────────────────
with tab_clusters:
    st.markdown("### 🔬 K-Means Clustering Results")

    clust_col1, clust_col2, clust_col3 = st.columns(3)
    with clust_col1:
        st.metric("Optimal K", best_k)
    with clust_col2:
        st.metric("Silhouette Score", f"{sil_score:.4f}")
    with clust_col3:
        st.metric("Total Tracks", f"{len(df_original):,}")

    st.markdown("---")

    clust_img_col1, clust_img_col2 = st.columns(2)

    with clust_img_col1:
        st.markdown("#### Elbow Method & Silhouette Analysis")
        img_path = os.path.join(OUTPUTS_DIR, "elbow_silhouette.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    with clust_img_col2:
        st.markdown("#### Clusters (Energy vs Danceability)")
        img_path = os.path.join(OUTPUTS_DIR, "clusters_2d.png")
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Cluster Size Distribution")
    cluster_counts = df_original["cluster"].value_counts().sort_index()
    cluster_df = pd.DataFrame({
        "Cluster": cluster_counts.index,
        "Track Count": cluster_counts.values,
        "Percentage": (cluster_counts.values / len(df_original) * 100).round(1),
    })
    st.dataframe(cluster_df, use_container_width=True, hide_index=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:gray; font-size:0.85rem;'>"
    "🎵 Music EQ Recommender — AI-Powered Music Analysis & Equalizer Recommendation System"
    "</p>",
    unsafe_allow_html=True,
)

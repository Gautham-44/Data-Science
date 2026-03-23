# 🎵 AI-Powered Music Analysis & Equalizer Recommendation System

An end-to-end Data Science project that analyzes Spotify audio features, clusters songs using K-Means, recommends similar tracks via cosine similarity, and generates personalized 5-band EQ settings — all wrapped in an interactive Streamlit dashboard.

---

## 📌 Problem Statement

Music listeners often rely on generic equalizer presets that don't adapt to individual songs. This project bridges that gap by:

1. **Analyzing** audio features (energy, danceability, tempo, valence, etc.)
2. **Clustering** songs into meaningful groups using K-Means
3. **Recommending** similar songs via content-based filtering (cosine similarity)
4. **Generating** per-song EQ settings mapped from audio characteristics

---

## 🛠 Methodology

| Stage | Technique | Output |
|---|---|---|
| Data Cleaning | Dedup, null handling, scaling | Clean dataset |
| EDA | Histograms, heatmap, scatter plots | Saved PNGs in `outputs/` |
| Clustering | K-Means + Elbow + Silhouette | Optimal clusters |
| Recommendation | Cosine similarity matrix | Top-5 similar songs |
| EQ Engine | Rule-based feature→gain mapping | 5-band EQ curve |

---

## 📊 Results

- **Silhouette Score**: Reported after clustering (typically 0.20–0.35 on this feature set)
- **Recommendation Quality**: Cosine similarity scores shown alongside each recommendation
- **EQ Curves**: Adaptive per-song frequency response visualized as bar charts

See the `outputs/` directory for all generated plots after running the pipeline.

---

## 🚀 How to Run

### Prerequisites

- Python 3.9+

### 1. Install dependencies

```bash
cd music-eq-recommender
pip install -r requirements.txt
```

### 2. Generate the dataset (if not already present)

```bash
python generate_dataset.py
```

### 3. Launch the Streamlit app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### 4. Run the pipeline programmatically (optional)

```python
from src.data_preprocessing import load_data, clean_data, scale_features
from src.eda import run_full_eda
from src.model import find_optimal_k, train_kmeans, evaluate_clustering
from src.recommender import build_similarity_matrix, recommend_songs
from src.eq_engine import generate_eq_settings, plot_eq_curve

df = load_data("data/spotify_tracks.csv")
df = clean_data(df)
features = ["danceability", "energy", "loudness", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
df_scaled, scaler = scale_features(df, features)
run_full_eda(df, df_scaled, save_dir="outputs")
```

---

## 📁 Project Structure

```
music-eq-recommender/
├── data/
│   └── spotify_tracks.csv
├── notebooks/
├── outputs/              # All generated plots
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── model.py
│   ├── recommender.py
│   └── eq_engine.py
├── app.py                # Streamlit dashboard
├── generate_dataset.py   # Synthetic dataset generator
├── requirements.txt
└── README.md
```

---

## 📝 Dataset

The project ships with a synthetic dataset (`data/spotify_tracks.csv`) modeled after Spotify's audio features API. You can replace it with any real Spotify dataset (e.g., [Kaggle Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)) as long as it contains the required columns.

---

## 📜 License

MIT

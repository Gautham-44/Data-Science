"""
generate_dataset.py
-------------------
Generate a realistic synthetic Spotify-style dataset (~2 000 tracks)
with genre-correlated audio feature distributions.

Usage:
    python generate_dataset.py
"""

import os
import random
import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────

NUM_TRACKS = 2000
OUTPUT_PATH = os.path.join("data", "spotify_tracks.csv")

# Genre → (mean, std) for each audio feature.
# Values are calibrated to resemble real Spotify distributions.
GENRE_PROFILES = {
    "Pop": {
        "danceability": (0.70, 0.10), "energy": (0.65, 0.12),
        "loudness": (-6.0, 2.0), "speechiness": (0.06, 0.04),
        "acousticness": (0.20, 0.15), "instrumentalness": (0.01, 0.02),
        "liveness": (0.15, 0.10), "valence": (0.60, 0.18),
        "tempo": (120, 15), "duration_ms": (210000, 30000),
        "popularity": (65, 15),
    },
    "Rock": {
        "danceability": (0.50, 0.12), "energy": (0.78, 0.12),
        "loudness": (-5.5, 2.5), "speechiness": (0.05, 0.03),
        "acousticness": (0.15, 0.15), "instrumentalness": (0.05, 0.08),
        "liveness": (0.20, 0.12), "valence": (0.50, 0.20),
        "tempo": (128, 20), "duration_ms": (250000, 50000),
        "popularity": (55, 18),
    },
    "Hip-Hop": {
        "danceability": (0.75, 0.10), "energy": (0.65, 0.15),
        "loudness": (-6.5, 2.0), "speechiness": (0.18, 0.10),
        "acousticness": (0.12, 0.12), "instrumentalness": (0.01, 0.02),
        "liveness": (0.15, 0.10), "valence": (0.50, 0.20),
        "tempo": (95, 20), "duration_ms": (220000, 35000),
        "popularity": (70, 15),
    },
    "Electronic": {
        "danceability": (0.72, 0.12), "energy": (0.80, 0.10),
        "loudness": (-5.0, 2.0), "speechiness": (0.06, 0.04),
        "acousticness": (0.05, 0.08), "instrumentalness": (0.40, 0.30),
        "liveness": (0.15, 0.10), "valence": (0.45, 0.22),
        "tempo": (128, 15), "duration_ms": (300000, 60000),
        "popularity": (50, 20),
    },
    "Jazz": {
        "danceability": (0.55, 0.15), "energy": (0.40, 0.18),
        "loudness": (-10.0, 3.0), "speechiness": (0.04, 0.03),
        "acousticness": (0.70, 0.20), "instrumentalness": (0.30, 0.25),
        "liveness": (0.20, 0.15), "valence": (0.55, 0.20),
        "tempo": (115, 25), "duration_ms": (280000, 70000),
        "popularity": (35, 15),
    },
    "Classical": {
        "danceability": (0.30, 0.12), "energy": (0.25, 0.15),
        "loudness": (-18.0, 5.0), "speechiness": (0.04, 0.02),
        "acousticness": (0.90, 0.08), "instrumentalness": (0.85, 0.12),
        "liveness": (0.12, 0.10), "valence": (0.30, 0.18),
        "tempo": (100, 30), "duration_ms": (350000, 100000),
        "popularity": (30, 15),
    },
    "R&B": {
        "danceability": (0.68, 0.12), "energy": (0.55, 0.15),
        "loudness": (-7.5, 2.5), "speechiness": (0.08, 0.06),
        "acousticness": (0.30, 0.20), "instrumentalness": (0.02, 0.03),
        "liveness": (0.14, 0.10), "valence": (0.55, 0.20),
        "tempo": (105, 20), "duration_ms": (230000, 35000),
        "popularity": (60, 15),
    },
    "Metal": {
        "danceability": (0.40, 0.12), "energy": (0.90, 0.08),
        "loudness": (-4.0, 2.0), "speechiness": (0.06, 0.04),
        "acousticness": (0.05, 0.06), "instrumentalness": (0.10, 0.15),
        "liveness": (0.25, 0.15), "valence": (0.35, 0.18),
        "tempo": (140, 25), "duration_ms": (290000, 60000),
        "popularity": (45, 18),
    },
    "Country": {
        "danceability": (0.58, 0.12), "energy": (0.60, 0.15),
        "loudness": (-7.0, 2.5), "speechiness": (0.04, 0.03),
        "acousticness": (0.45, 0.20), "instrumentalness": (0.02, 0.04),
        "liveness": (0.18, 0.12), "valence": (0.65, 0.18),
        "tempo": (118, 18), "duration_ms": (220000, 35000),
        "popularity": (50, 18),
    },
    "Reggae": {
        "danceability": (0.72, 0.10), "energy": (0.55, 0.15),
        "loudness": (-8.0, 2.5), "speechiness": (0.07, 0.05),
        "acousticness": (0.25, 0.18), "instrumentalness": (0.05, 0.08),
        "liveness": (0.18, 0.12), "valence": (0.70, 0.15),
        "tempo": (90, 15), "duration_ms": (240000, 40000),
        "popularity": (40, 18),
    },
}

# Artist pools per genre (synthetic names for realism)
ARTIST_POOLS = {
    "Pop": ["Aria Nova", "Lux Valentina", "Mika Stars", "Zoe Belle",
            "Theo Bright", "Clara Moon", "Dylan Wave", "Jade Park"],
    "Rock": ["The Iron Wolves", "Crimson Tide", "Echo Chamber", "Granite Sky",
             "Rust & Bone", "Voltage", "Dead Frequency", "Atlas Reign"],
    "Hip-Hop": ["Lil Quantum", "MC Flux", "Nova Bars", "King Cipher",
                "Blaze Theory", "Drift Lyric", "Omen Rhymes", "Sable Ink"],
    "Electronic": ["Synthwave Delta", "Neon Pulse", "Binary Sunset", "Orbit",
                   "Glitch Horizon", "Phase Shift", "Axiom", "Cosmic Drift"],
    "Jazz": ["Miles Ashford", "Billie Raine", "Oscar Vance", "Thelonious Gray",
             "Ella Sway", "Duke Harmony", "Chet Hollow", "Nina Chord"],
    "Classical": ["Ensemble Lumière", "Opus Collective", "Solaris Quartet",
                  "Aether Symphony", "Cadenza Trio", "Elysian Strings"],
    "R&B": ["Silk Avenue", "Kendall Haze", "Opal Reign", "Velvet Cruz",
            "Jasmine Lake", "Dion Skye", "Amara Cole", "Phoenix Ray"],
    "Metal": ["Obsidian Forge", "Wraith Engine", "Venom Circuit",
              "Skull Throne", "Infernal Axis", "Doom Synth", "Iron Hydra"],
    "Country": ["Dusty Roads", "Hank Rivers", "Jolene West", "Colt Mason",
                "Daisy Ridge", "Bo Steele", "Ruby Creek", "Clay Harper"],
    "Reggae": ["Irie Sun", "Jah Breeze", "Island Roots", "Kingston Echo",
               "Rasta Vibe", "Lion Dub", "Tropical Pulse", "Reef Tone"],
}

# Track-name word pools for procedural name generation
ADJECTIVES = [
    "Midnight", "Golden", "Electric", "Velvet", "Neon", "Silent", "Burning",
    "Crystal", "Fading", "Echoing", "Rising", "Floating", "Shattered",
    "Dreamy", "Savage", "Frozen", "Wild", "Cosmic", "Liquid", "Thunder",
    "Crimson", "Shadow", "Violet", "Infinite", "Sacred", "Hollow", "Lost",
    "Bright", "Twisted", "Gentle", "Darkened", "Blazing", "Eternal",
]
NOUNS = [
    "Rain", "Fire", "Lights", "Horizon", "Waves", "Storm", "Heart",
    "Sky", "Dream", "Soul", "Night", "Dawn", "Road", "Echo", "Flame",
    "River", "Moon", "Stars", "City", "Wind", "Ocean", "Thunder",
    "Pulse", "Ghost", "Crown", "Bridge", "Garden", "Dust", "Mirror",
    "Rhythm", "Shadow", "Veil", "Rise", "Kingdom", "Diamonds",
]


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value between lo and hi."""
    return max(lo, min(hi, value))


def _generate_track_name(used_names: set) -> str:
    """Generate a unique track name."""
    for _ in range(200):
        name = f"{random.choice(ADJECTIVES)} {random.choice(NOUNS)}"
        if name not in used_names:
            used_names.add(name)
            return name
    # Fallback: append a number
    name = f"{random.choice(ADJECTIVES)} {random.choice(NOUNS)} {random.randint(1, 999)}"
    used_names.add(name)
    return name


def generate_dataset() -> pd.DataFrame:
    """Generate a synthetic Spotify-style dataset."""
    rng = np.random.default_rng(42)
    random.seed(42)

    genres = list(GENRE_PROFILES.keys())
    tracks_per_genre = NUM_TRACKS // len(genres)
    extra = NUM_TRACKS - tracks_per_genre * len(genres)

    rows = []
    used_names: set = set()

    for i, genre in enumerate(genres):
        profile = GENRE_PROFILES[genre]
        n = tracks_per_genre + (1 if i < extra else 0)

        for _ in range(n):
            track_name = _generate_track_name(used_names)
            artist = random.choice(ARTIST_POOLS[genre])

            row = {
                "track_name": track_name,
                "artist": artist,
                "genre": genre,
            }

            # Sample each feature from a normal distribution, then clamp
            for feat, (mu, sigma) in profile.items():
                val = rng.normal(mu, sigma)
                if feat == "loudness":
                    val = _clamp(val, -60.0, 0.0)
                elif feat == "tempo":
                    val = _clamp(val, 40.0, 220.0)
                    val = round(val, 1)
                elif feat == "duration_ms":
                    val = int(_clamp(val, 60000, 600000))
                elif feat == "popularity":
                    val = int(_clamp(val, 0, 100))
                else:
                    val = round(_clamp(val, 0.0, 1.0), 4)

                row[feat] = val

            rows.append(row)

    df = pd.DataFrame(rows)
    # Shuffle so genres are interleaved
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✅ Generated {len(df)} tracks → {OUTPUT_PATH}")
    print(f"   Genres: {sorted(df['genre'].unique())}")
    print(f"   Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()

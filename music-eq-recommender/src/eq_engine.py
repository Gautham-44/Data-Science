"""
eq_engine.py
------------
Rule-based equalizer recommendation engine.

Maps audio features to 5-band EQ gain settings and provides visualization.

EQ Bands
--------
  Band 1 — 60 Hz   (Sub-bass / Bass)
  Band 2 — 230 Hz  (Low-mid)
  Band 3 — 910 Hz  (Mid)
  Band 4 — 3 kHz   (High-mid / Presence)
  Band 5 — 14 kHz  (Treble / Brilliance)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict

# ── Constants ──────────────────────────────────────────────────────────────────

EQ_BANDS = ["60 Hz", "230 Hz", "910 Hz", "3 kHz", "14 kHz"]

# Thresholds (applied to **original** feature values, not scaled)
HIGH_ENERGY_THRESHOLD = 0.65
LOW_ENERGY_THRESHOLD = 0.40
HIGH_TEMPO_THRESHOLD = 125.0
HIGH_DANCEABILITY_THRESHOLD = 0.65
HIGH_ACOUSTICNESS_THRESHOLD = 0.55
HIGH_VALENCE_THRESHOLD = 0.65
HIGH_SPEECHINESS_THRESHOLD = 0.12


def generate_eq_settings(features: dict) -> Dict[str, float]:
    """
    Generate 5-band EQ gain settings from a song's audio features.

    The function uses a rule-based approach that blends multiple
    feature-driven adjustments, then clips gains to [-12, +12] dB.

    Parameters
    ----------
    features : dict
        Must contain keys like 'energy', 'danceability', 'tempo',
        'acousticness', 'valence', 'speechiness'.  Values should be on
        their *original* Spotify scale (0-1 for most, BPM for tempo).

    Returns
    -------
    dict
        Mapping of band name → gain (dB), e.g. {"60 Hz": 4.0, ...}.
    """
    energy = float(features.get("energy", 0.5))
    danceability = float(features.get("danceability", 0.5))
    tempo = float(features.get("tempo", 120))
    acousticness = float(features.get("acousticness", 0.2))
    valence = float(features.get("valence", 0.5))
    speechiness = float(features.get("speechiness", 0.05))

    # Start from flat (0 dB)
    gains = np.zeros(5, dtype=float)

    # ── Rule 1: Energy + Tempo → Bass & Treble boost ──────────────────────
    if energy >= HIGH_ENERGY_THRESHOLD and tempo >= HIGH_TEMPO_THRESHOLD:
        gains += np.array([6.0, 2.0, 0.0, 3.0, 5.0])
    elif energy >= HIGH_ENERGY_THRESHOLD:
        gains += np.array([4.0, 3.0, 1.0, 2.0, 1.0])

    # ── Rule 2: Low energy + acoustic → Mid-forward ───────────────────────
    if energy < LOW_ENERGY_THRESHOLD and acousticness >= HIGH_ACOUSTICNESS_THRESHOLD:
        gains += np.array([-2.0, 1.0, 4.0, 3.0, 1.0])
    elif energy < LOW_ENERGY_THRESHOLD:
        gains += np.array([0.0, 2.0, 4.0, 2.0, 0.0])

    # ── Rule 3: Danceability → V-shape boost ──────────────────────────────
    if danceability >= HIGH_DANCEABILITY_THRESHOLD:
        gains += np.array([3.0, 1.0, -1.0, 1.0, 3.0])

    # ── Rule 4: Valence → Brightness lift ─────────────────────────────────
    if valence >= HIGH_VALENCE_THRESHOLD:
        gains += np.array([0.0, 0.0, 1.0, 2.0, 2.0])

    # ── Rule 5: Speechiness → Voice-band presence ─────────────────────────
    if speechiness >= HIGH_SPEECHINESS_THRESHOLD:
        gains += np.array([-1.0, 0.0, 3.0, 2.0, -1.0])

    # Clip to realistic range
    gains = np.clip(gains, -12.0, 12.0)

    eq_settings = {band: round(float(g), 1) for band, g in zip(EQ_BANDS, gains)}
    return eq_settings


def get_eq_description(eq_settings: Dict[str, float]) -> str:
    """Return a human-readable summary of the EQ profile."""
    bass = eq_settings.get("60 Hz", 0)
    mid = eq_settings.get("910 Hz", 0)
    treble = eq_settings.get("14 kHz", 0)

    parts = []
    if bass >= 4:
        parts.append("Heavy bass boost")
    elif bass >= 2:
        parts.append("Moderate bass boost")
    elif bass <= -2:
        parts.append("Reduced bass")

    if mid >= 3:
        parts.append("forward mids")
    elif mid <= -1:
        parts.append("scooped mids")

    if treble >= 4:
        parts.append("bright treble")
    elif treble >= 2:
        parts.append("slight treble lift")
    elif treble <= -1:
        parts.append("rolled-off treble")

    if not parts:
        return "Flat / Neutral EQ"
    return ", ".join(parts).capitalize()


def plot_eq_curve(
    eq_settings: Dict[str, float],
    song_name: str = "Song",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Generate a stylized EQ curve bar chart.

    Parameters
    ----------
    eq_settings : dict
        Band → gain mapping.
    song_name : str
        Song name for the title.
    save_path : str | None
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    bands = list(eq_settings.keys())
    gains = list(eq_settings.values())

    fig, ax = plt.subplots(figsize=(8, 4.5))

    colors = []
    for g in gains:
        if g > 0:
            colors.append("#2A9D8F")
        elif g < 0:
            colors.append("#E76F51")
        else:
            colors.append("#6C757D")

    bars = ax.bar(bands, gains, color=colors, edgecolor="white", width=0.55, zorder=3)

    # Value labels on bars
    for bar, g in zip(bars, gains):
        y = bar.get_height()
        offset = 0.3 if g >= 0 else -0.5
        ax.text(
            bar.get_x() + bar.get_width() / 2, y + offset,
            f"{g:+.1f} dB", ha="center", va="bottom" if g >= 0 else "top",
            fontsize=10, fontweight="bold",
        )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="-")
    ax.set_xlabel("Frequency Band", fontsize=11)
    ax.set_ylabel("Gain (dB)", fontsize=11)
    ax.set_title(f"🎧 EQ Settings — {song_name}", fontsize=13, fontweight="bold")
    ax.set_ylim(min(gains) - 2, max(gains) + 2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[eq_engine] Saved → {save_path}")

    return fig

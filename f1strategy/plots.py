"""Matplotlib figures used by the Streamlit app."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

COMPOUND_COLORS = {"SOFT": "#E8002D", "MEDIUM": "#FFD400", "HARD": "#EBEBEB", "INTERMEDIATE": "#39B54A", "WET": "#0067FF"}


def plot_pit_window(df: pd.DataFrame, title: str, mc: pd.DataFrame | None = None):
    """Time lost per pit lap (deterministic), optionally with the Monte-Carlo mean and P10-P90 band."""
    fig, ax = plt.subplots(figsize=(9, 4))
    best = df.loc[df["TimeLost"].idxmin()]
    ax.plot(df["PitLap"], df["DeltaToBest"], color="#E10600", lw=2, label="Deterministic")
    if mc is not None:
        base = mc["Mean"].min()
        ax.plot(mc["PitLap"], mc["Mean"] - base, color="#333", lw=1.5, ls="--", label="Monte-Carlo mean")
        ax.fill_between(mc["PitLap"], mc["P10"] - base, mc["P90"] - base, color="#333", alpha=0.12, label="P10-P90")
    ax.axvline(best["PitLap"], color="#E10600", ls=":", lw=1)
    ax.set_xlabel("Pit lap")
    ax.set_ylabel("Time lost vs best pit lap (s)")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_tyre_strategy(laps: pd.DataFrame, drivers: list[str], title: str):
    """Stint bars per driver, colored by compound."""
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.45 * len(drivers) + 1)))
    for i, driver in enumerate(drivers):
        d = laps[(laps["Driver"] == driver)]
        for _, st in d.groupby("Stint"):
            comp = st["Compound"].mode().iloc[0] if not st["Compound"].mode().empty else "UNKNOWN"
            start, n = st["LapNumber"].min(), st["LapNumber"].max() - st["LapNumber"].min() + 1
            ax.barh(i, n, left=start - 1, color=COMPOUND_COLORS.get(comp, "#999"), edgecolor="black", height=0.65)
    ax.set_yticks(range(len(drivers)))
    ax.set_yticklabels(drivers)
    ax.invert_yaxis()
    ax.set_xlabel("Lap")
    ax.set_title(title)
    ax.legend(
        handles=[mpatches.Patch(color=c, label=k, ec="black") for k, c in COMPOUND_COLORS.items() if k in ("SOFT", "MEDIUM", "HARD")],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    fig.tight_layout()
    return fig


def plot_degradation_curves(model, max_age: int = 35):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ages = range(1, max_age + 1)
    for comp, color in (("SOFT", COMPOUND_COLORS["SOFT"]), ("MEDIUM", "#E0B800"), ("HARD", "#888")):
        ax.plot(list(ages), [model.delta(comp, a) for a in ages], color=color, lw=2, label=comp)
    ax.set_xlabel("Tire age (laps)")
    ax.set_ylabel("Lap-time delta vs new MEDIUM (s)")
    ax.set_title("Fitted degradation curves (fuel-corrected)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig

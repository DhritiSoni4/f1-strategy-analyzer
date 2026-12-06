"""Interactive Plotly figures for the app (dark, F1-pit-wall styling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from f1strategy.data import DRY_COMPOUNDS
from f1strategy.tire_model import DegradationModel

RED = "#E10600"
COMPOUND_COLORS = {"SOFT": "#FF3B3B", "MEDIUM": "#FFD400", "HARD": "#F2F2F2", "INTERMEDIATE": "#39B54A", "WET": "#2D7DFF"}
GRID = "rgba(255,255,255,0.08)"
MUTED = "rgba(255,255,255,0.55)"


def _style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        title=dict(text=title, font=dict(size=15), x=0.0) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        font=dict(family="Inter, system-ui, sans-serif"),
        hoverlabel=dict(bgcolor="#1b1b22"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def pit_window_figure(
    det: pd.DataFrame,
    mc: pd.DataFrame,
    best_lap: int,
    robust_lap: int,
    actual_lap: int | None = None,
) -> go.Figure:
    """Time lost versus the best pit lap: deterministic curve plus Monte-Carlo expected regret and its P10-P90 band."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mc["PitLap"], y=mc["RegretP90"], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=mc["PitLap"], y=mc["RegretP10"], fill="tonexty", line=dict(width=0),
            fillcolor="rgba(255,255,255,0.12)", name="Simulated regret, P10-P90", hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(x=mc["PitLap"], y=mc["RegretMean"], name="Expected regret (Monte-Carlo)", line=dict(color="white", width=2, dash="dash"),
                   hovertemplate="Lap %{x}<br>+%{y:.2f} s vs hindsight-best lap<extra></extra>")
    )
    fig.add_trace(
        go.Scatter(x=det["PitLap"], y=det["DeltaToBest"], name="Deterministic", line=dict(color=RED, width=3),
                   hovertemplate="Lap %{x}<br>+%{y:.2f} s<extra></extra>")
    )
    fig.add_vline(x=best_lap, line=dict(color=RED, width=1, dash="dot"), annotation_text=f"Optimal L{best_lap}", annotation_font_color=RED)
    if actual_lap is not None and det["PitLap"].min() <= actual_lap <= det["PitLap"].max():
        fig.add_vline(x=actual_lap, line=dict(color="#39B54A", width=2), annotation_text=f"Team pitted L{actual_lap}",
                      annotation_position="top left", annotation_font_color="#39B54A")
    fig.update_xaxes(title="Pit lap")
    fig.update_yaxes(title="Time lost vs best pit lap (s)", rangemode="tozero")
    fig.update_yaxes(range=[0, float(min(mc["RegretP90"].max(), det["DeltaToBest"].max() * 1.6 + 5))])
    return _style(fig, 400)


def tyre_strategy_figure(laps: pd.DataFrame, drivers: list[str]) -> go.Figure:
    fig = go.Figure()
    seen = set()
    for driver in drivers:
        d = laps[laps["Driver"] == driver]
        for stint, st in d.groupby("Stint"):
            comp = st["Compound"].mode()
            comp = comp.iloc[0] if not comp.empty else "UNKNOWN"
            start, end = int(st["LapNumber"].min()), int(st["LapNumber"].max())
            fig.add_trace(
                go.Bar(
                    y=[driver], x=[end - start + 1], base=[start - 1], orientation="h",
                    marker=dict(color=COMPOUND_COLORS.get(comp, "#888"), line=dict(color="#0e0e12", width=2)),
                    name=comp, legendgroup=comp, showlegend=comp not in seen,
                    hovertemplate=f"{driver} · {comp}<br>laps {start}-{end} ({end - start + 1})<extra></extra>",
                )
            )
            seen.add(comp)
    fig.update_layout(barmode="overlay", yaxis=dict(autorange="reversed", categoryorder="array", categoryarray=drivers))
    fig.update_xaxes(title="Lap")
    return _style(fig, max(260, 34 * len(drivers) + 110))


def stint_pace_figure(model: DegradationModel, driver_laps: pd.DataFrame) -> go.Figure:
    """Actual clean lap times with the model's prediction per stint, anchored on each stint's first 3 laps."""
    fig = go.Figure()
    d = driver_laps.loc[driver_laps["Clean"]].sort_values("LapNumber")
    for stint, st in d.groupby("Stint"):
        comp = st["Compound"].iloc[0]
        color = COMPOUND_COLORS.get(comp, "#888")
        fig.add_trace(
            go.Scatter(x=st["LapNumber"], y=st["LapTime"], mode="markers", name=f"Stint {int(stint)} · {comp}",
                       marker=dict(color=color, size=7, line=dict(color="#0e0e12", width=1)), legendgroup=f"s{stint}",
                       hovertemplate="Lap %{x:.0f}<br>%{y:.2f} s<extra></extra>")
        )
        if len(st) >= 5:
            anchor = st.iloc[:3]
            ref = (anchor["LapTime"].to_numpy() - model.fuel_per_lap * anchor["LapNumber"].to_numpy()
                   - model.delta(comp, anchor["TyreLife"].to_numpy())).mean()
            pred = ref + model.fuel_per_lap * st["LapNumber"].to_numpy() + model.delta(comp, st["TyreLife"].to_numpy())
            fig.add_trace(go.Scatter(x=st["LapNumber"], y=pred, mode="lines", name=f"Model, stint {int(stint)}", legendgroup=f"s{stint}",
                                     showlegend=False, line=dict(color=color, width=3), hovertemplate="Model: %{y:.2f} s<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Lap time (s)")
    return _style(fig, 340)


def lap_times_figure(laps: pd.DataFrame, drivers: list[str]) -> go.Figure:
    fig = go.Figure()
    for driver in drivers:
        d = laps[(laps["Driver"] == driver) & laps["Clean"]].sort_values("LapNumber")
        fig.add_trace(go.Scatter(x=d["LapNumber"], y=d["LapTime"], mode="lines+markers", name=driver, marker=dict(size=4),
                                 hovertemplate=f"{driver} lap %{{x:.0f}}<br>%{{y:.2f}} s<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Clean lap time (s)")
    return _style(fig, 360)


def undercut_heatmap(gain_fn, ages: range, delays: range) -> go.Figure:
    z = [[gain_fn(a, k) for a in ages] for k in delays]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=list(ages), y=list(delays), colorscale=[[0, "#1b1b22"], [0.5, "#7a1d1d"], [1, "#FF3B3B"]],
            colorbar=dict(title="gain (s)"), hovertemplate="rival tire age %{x}<br>stays out %{y} laps<br>gain %{z:.2f} s<extra></extra>",
        )
    )
    fig.update_xaxes(title="Rival's tire age (laps)")
    fig.update_yaxes(title="Laps the rival stays out", dtick=1)
    return _style(fig, 330)


def degradation_figure(model: DegradationModel, max_age: int = 35) -> go.Figure:
    ages = np.arange(1, max_age + 1)
    fig = go.Figure()
    for c in DRY_COMPOUNDS:
        fig.add_trace(go.Scatter(x=ages, y=model.delta(c, ages), name=c, line=dict(color=COMPOUND_COLORS[c], width=3)))
    fig.update_xaxes(title="Tire age (laps)")
    fig.update_yaxes(title="Pace vs new MEDIUM (s)")
    return _style(fig, 330)


def _short(race: str) -> str:
    return race.replace("2022 ", "'22 ").replace("2023 ", "'23 ")


def backtest_figure(overall: dict, per_race: dict) -> go.Figure:
    """Grouped bars per held-out race plus overall: flat baseline, pooled model, calibrated model."""
    names = list(per_race) + ["All races"]
    order = [("flat", "Flat baseline", "#6b6b75"), ("pooled", "Pooled model", "#FFD400"), ("calibrated", "Calibrated model", RED)]
    fig = go.Figure()
    for key, label, color in order:
        ys = [per_race[r]["tire_rmse_s"][key] for r in per_race] + [overall["tire_rmse_s"][key]]
        fig.add_trace(go.Bar(x=[_short(n) for n in names], y=ys, name=label, marker_color=color,
                             hovertemplate=f"{label}<br>%{{y:.2f}} s<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="RMSE on held-out laps (s), lower is better")
    fig.update_xaxes(tickangle=-60)
    return _style(fig, 420)


def interval_figure(tire: dict, pit: dict) -> go.Figure:
    """Forest plot: each claim as a point with its 95% bootstrap interval. Zero (or the dashed line) means no effect."""
    rows = [
        ("Pooled model vs flat", tire["gain_pooled_vs_flat_pct"], "#FFD400"),
        ("Circuit prior vs flat", tire["gain_circuit_prior_vs_flat_pct"], "#FF8A3D"),
        ("Calibrated vs flat", tire["gain_calibrated_vs_flat_pct"], RED),
        ("Calibrated + prior blend vs flat", tire["gain_blend_vs_flat_pct"], "#C23B3B"),
    ]
    fig = make_subplots(rows=2, cols=1, subplot_titles=("Tire model: % lower error than the flat baseline (right of zero is better)", "Pit call: optimizer minus mid-race, in laps (left of zero is better)"),
                        vertical_spacing=0.2, row_heights=[0.62, 0.38])
    for label, v, color in rows:
        fig.add_trace(go.Scatter(x=[v["value"]], y=[label], mode="markers", marker=dict(size=11, color=color), showlegend=False,
                                 error_x=dict(type="data", symmetric=False, array=[v["hi"] - v["value"]], arrayminus=[v["value"] - v["lo"]], color=color, thickness=2),
                                 hovertemplate=f"{label}<br>%{{x:.1f}}% [{v['lo']:.1f}, {v['hi']:.1f}]<extra></extra>"), row=1, col=1)
    for label, key, color in [("Optimizer (pooled)", "optimizer_minus_midrace", RED), ("Optimizer (circuit prior)", "prior_optimizer_minus_midrace", "#FF8A3D")]:
        v = pit[key]
        fig.add_trace(go.Scatter(x=[v["value"]], y=[label], mode="markers", marker=dict(size=11, color=color), showlegend=False,
                                 error_x=dict(type="data", symmetric=False, array=[v["hi"] - v["value"]], arrayminus=[v["value"] - v["lo"]], color=color, thickness=2),
                                 hovertemplate=f"{label}<br>%{{x:.2f}} laps [{v['lo']:.2f}, {v['hi']:.2f}]<extra></extra>"), row=2, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color="#8a8a95", row=1, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color="#8a8a95", row=2, col=1)
    fig.update_xaxes(title_text="% error reduction", row=1, col=1)
    fig.update_xaxes(title_text="mean abs. error difference (laps)", row=2, col=1)
    fig = _style(fig, 430)
    fig.update_layout(margin=dict(l=230, r=20, t=40, b=10))
    return fig


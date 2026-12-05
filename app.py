"""Streamlit app: pit-window optimizer, Monte-Carlo robustness, undercut calculator, model diagnostics.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from f1strategy.data import DRY_COMPOUNDS, RACES, estimate_pit_loss, load_races
from f1strategy.fit import MODEL_PATH
from f1strategy.montecarlo import MCConfig, robust_pit_lap, simulate_pit_window
from f1strategy.optimizer import Situation, best_one_stop, evaluate_one_stop, pit_window
from f1strategy.plots import plot_degradation_curves, plot_pit_window, plot_tyre_strategy
from f1strategy.tire_model import DegradationModel
from f1strategy.undercut import overcut_gain, undercut_gain

st.set_page_config(page_title="F1 Strategy Analyzer", page_icon="🏎️", layout="wide")
st.title("🏎️ F1 Strategy Analyzer")
st.caption("Tire-degradation model, pit-window optimizer, Monte-Carlo robustness and undercut calculator on FastF1 data (2023 season).")


@st.cache_data(show_spinner="Loading race data (FastF1 cache)...")
def get_laps() -> pd.DataFrame:
    return load_races(RACES)


@st.cache_resource
def get_model() -> DegradationModel:
    if MODEL_PATH.exists():
        return DegradationModel.from_json(MODEL_PATH)
    return DegradationModel.fit(get_laps())


laps_all = get_laps()
pooled = get_model()
race_names = sorted(laps_all["Race"].unique())
race = st.sidebar.selectbox("Race", race_names, index=race_names.index("2023 Bahrain") if "2023 Bahrain" in race_names else 0)
laps = laps_all[laps_all["Race"] == race]
total_laps = int(laps["LapNumber"].max())
pit_loss_est = estimate_pit_loss(laps)
st.sidebar.metric("Race laps", total_laps)
st.sidebar.metric("Estimated pit-stop loss", f"{pit_loss_est:.1f} s", help="Median of (in-lap + out-lap - 2 x clean lap) over green-flag stops.")

tab_pit, tab_under, tab_strategy, tab_model = st.tabs(["Pit window", "Undercut / overcut", "Race strategies", "Model & backtest"])

# ---------------------------------------------------------------- Pit window
with tab_pit:
    drivers = sorted(laps["Driver"].unique())
    c1, c2, c3 = st.columns(3)
    driver = c1.selectbox("Driver", drivers)
    current_lap = c2.slider("Current lap (0 = from the start)", 0, total_laps - 8, 0)
    next_compound = c3.selectbox("Compound after the stop", ["Best of all"] + list(DRY_COMPOUNDS))

    d = laps[laps["Driver"] == driver].sort_values("LapNumber")
    if current_lap == 0:
        row = d.iloc[0]
        compound, age = row["Compound"], 0
    else:
        row = d[d["LapNumber"] == current_lap]
        row = row.iloc[0] if not row.empty else d[d["LapNumber"] <= current_lap].iloc[-1]
        compound, age = row["Compound"], int(row["TyreLife"]) if pd.notna(row["TyreLife"]) else current_lap

    if compound not in DRY_COMPOUNDS:
        st.warning(f"{driver} is on {compound} tires at this point; the dry-tire model does not apply.")
    else:
        calibrate = st.checkbox(
            "Calibrate the model to this race using laps already run",
            value=current_lap >= 15,
            disabled=current_lap < 15,
            help="Rescales fuel and wear using this race's laps up to the current lap (needs lap 15+).",
        )
        model = pooled.calibrate(laps, max_lap=current_lap) if calibrate and current_lap >= 15 else pooled
        used = tuple(sorted(set(d[d["LapNumber"] <= max(current_lap, 1)]["Compound"].dropna()) & set(DRY_COMPOUNDS) - {compound}))
        sit = Situation(compound=compound, tire_age=age, current_lap=current_lap, total_laps=total_laps, pit_loss=pit_loss_est, compounds_used=used)
        st.write(f"**{driver}** on **{compound}** (age {age}), lap {current_lap} of {total_laps}")

        nxt = None if next_compound == "Best of all" else next_compound
        try:
            best = best_one_stop(model, sit, (nxt,) if nxt else DRY_COMPOUNDS)
            df = evaluate_one_stop(model, sit, best["compound"])
            lo, hi = pit_window(df, 0.5)
            mc = simulate_pit_window(model, sit, best["compound"], MCConfig())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Optimal pit lap", best["pit_lap"])
            m2.metric("Fit within 0.5 s", f"laps {lo}-{hi}")
            m3.metric("Next compound", best["compound"])
            m4.metric("Robust lap (Monte-Carlo)", robust_pit_lap(mc), help="Lowest expected time lost with uncertain wear and a possible safety car.")
            st.pyplot(plot_pit_window(df, f"{driver}: time lost vs pit lap ({race})", mc))
            with st.expander("Monte-Carlo table"):
                st.dataframe(mc.round(2), width="stretch")
            st.caption("Totals are time lost relative to the model's reference tire. Fuel burn and driver pace are identical across candidates and cancel out.")
        except ValueError as e:
            st.info(str(e))

# ---------------------------------------------------------------- Undercut / overcut
with tab_under:
    st.subheader("Does pitting first beat staying out?")
    a, b, c, dly = st.columns(4)
    rival_comp = a.selectbox("Rival's current tire", DRY_COMPOUNDS, index=1)
    rival_age = b.slider("Rival's tire age", 1, 40, 18)
    new_comp = c.selectbox("Fresh tire", DRY_COMPOUNDS, index=2)
    delay = dly.slider("Rival stays out (laps)", 1, 5, 2)
    gain = undercut_gain(pooled, rival_comp, rival_age, new_comp, delay)
    st.metric("Undercut gain", f"{gain:+.2f} s", help="Gap to the rival must be smaller than this for the undercut to work.")
    st.metric("Overcut gain for the car staying out", f"{overcut_gain(pooled, rival_comp, rival_age, new_comp, delay):+.2f} s")
    st.caption("Both cars pay the same pit loss, so it cancels. This is the pace gap accumulated while the stops are staggered.")

# ---------------------------------------------------------------- Strategies
with tab_strategy:
    picked = st.multiselect("Drivers", sorted(laps["Driver"].unique()), default=sorted(laps["Driver"].unique())[:8])
    if picked:
        st.pyplot(plot_tyre_strategy(laps, picked, f"Tire strategy, {race}"))

# ---------------------------------------------------------------- Model & backtest
with tab_model:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.pyplot(plot_degradation_curves(pooled))
    with c2:
        st.write(f"Fit on **{pooled.n_laps:,}** clean laps from {len(pooled.trained_on)} races. Fuel effect: **{pooled.fuel_per_lap:+.3f} s/lap**.")
        st.dataframe(pd.DataFrame(pooled.compounds).T.rename(columns={"offset": "offset (s)", "a": "wear a (s/lap)", "b": "wear b (s/lap²)"}))
    bt = Path(__file__).parent / "results" / "backtest.json"
    if bt.exists():
        res = json.loads(bt.read_text())["overall"]
        st.subheader("Leave-one-race-out backtest")
        st.dataframe(pd.DataFrame({"RMSE (s)": res["tire_rmse_s"], "MAE (s)": res["tire_mae_s"]}))
        st.caption(f"{res['n_scored_laps']:,} held-out laps. Regenerate with `python -m f1strategy.backtest`.")

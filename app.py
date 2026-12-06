"""F1 Strategy Analyzer: interactive pit-wall style app.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from f1strategy import charts
from f1strategy.circuit import CircuitPrior, PitLossPrior, TireLife, circuit_of
from f1strategy.data import DRY_COMPOUNDS, estimate_pit_loss, first_stops, load_laps
from f1strategy.fit import MODEL_PATH
from f1strategy.montecarlo import MCConfig, robust_pit_lap, simulate_pit_window
from f1strategy.optimizer import Situation, best_one_stop, best_strategy, evaluate_one_stop, pit_window
from f1strategy.tire_model import DegradationModel
from f1strategy.undercut import overcut_gain, undercut_gain

st.set_page_config(page_title="F1 Strategy Analyzer", page_icon="🏎️", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
  .block-container {padding-top: 1.6rem; max-width: 1280px;}
  .hero {display:flex; align-items:center; gap:14px; margin-bottom:.2rem;}
  .hero .bar {width:6px; height:46px; background:#E10600; border-radius:3px;}
  .hero h1 {margin:0; font-size:2rem; letter-spacing:-.5px;}
  .sub {color:rgba(255,255,255,.55); margin:0 0 1.1rem 20px; font-size:.95rem;}
  .kpi {background:#17171d; border:1px solid rgba(255,255,255,.07); border-radius:12px; padding:14px 16px; height:100%;}
  .kpi .l {font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:rgba(255,255,255,.5);}
  .kpi .v {font-size:1.9rem; font-weight:700; line-height:1.15; margin-top:2px;}
  .kpi .n {font-size:.78rem; color:rgba(255,255,255,.45); margin-top:2px;}
  .kpi.hot {border-color:#E10600; box-shadow:0 0 0 1px rgba(225,6,0,.35) inset;}
  .chip {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:700; font-size:.78rem; color:#111;}
  .note {color:rgba(255,255,255,.5); font-size:.82rem;}
  div[data-testid="stTabs"] button {font-weight:600;}
</style>
""",
    unsafe_allow_html=True,
)

CHIP = {"SOFT": "#FF3B3B", "MEDIUM": "#FFD400", "HARD": "#F2F2F2"}


def kpi(label: str, value: str, note: str = "", hot: bool = False) -> str:
    return f'<div class="kpi{" hot" if hot else ""}"><div class="l">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>'


def chip(compound: str) -> str:
    return f'<span class="chip" style="background:{CHIP.get(compound, "#888")}">{compound}</span>'


@st.cache_data(show_spinner="Loading laps...")
def get_laps() -> pd.DataFrame:
    return load_laps()


@st.cache_resource
def get_model() -> DegradationModel:
    return DegradationModel.from_json(MODEL_PATH) if MODEL_PATH.exists() else DegradationModel.fit(get_laps())


@st.cache_resource(show_spinner="Learning this circuit from the other races...")
def get_prior(race: str) -> CircuitPrior:
    """Prior built from every *other* race, so the selected race never informs its own prior."""
    return CircuitPrior.fit(get_model(), get_laps().query("Race != @race"))


@st.cache_resource(show_spinner=False)
def get_life(race: str) -> dict[str, int]:
    """Usable laps per compound at this circuit, learned from the other races only."""
    prior = get_prior(race)
    return TireLife.fit(get_laps().query("Race != @race")).for_race(prior.scales_for(race)[1])


@st.cache_data
def race_pit_loss(race: str) -> float:
    return estimate_pit_loss(get_laps().query("Race == @race"))


laps_all, pooled = get_laps(), get_model()
races = sorted(laps_all["Race"].unique())

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🏁 Race")
    race = st.selectbox("Grand Prix", races, index=races.index("2023 Bahrain") if "2023 Bahrain" in races else 0, label_visibility="collapsed")
    laps = laps_all[laps_all["Race"] == race]
    total_laps = int(laps["LapNumber"].max())
    pit_loss = race_pit_loss(race)
    c1, c2 = st.columns(2)
    c1.metric("Laps", total_laps)
    c2.metric("Pit loss", f"{pit_loss:.1f}s", help="Median of (in-lap + out-lap - 2 x local clean lap) over green-flag stops, estimated from this race's data.")
    st.divider()
    st.markdown("### 🎲 Simulation")
    wear_sigma = st.slider("Wear uncertainty", 0.0, 0.6, 0.25, 0.05, help="Spread of the wear multiplier in each simulated race. Higher means more races where tires hit their usable life early, which pushes the robust lap.")
    sc_prob = st.slider("Safety-car chance", 0.0, 1.0, 0.45, 0.05, help="Probability of a safety car in the remaining race. Stops under it cost ~45% of a normal stop, and the team pits under it if one comes before the planned stop.")
    st.divider()
    years = " and ".join(sorted({r.split()[0] for r in pooled.trained_on}))
    st.caption(f"Model fit on {pooled.n_laps:,} clean laps from {len(pooled.trained_on)} races ({years}). Data: FastF1.")

st.markdown('<div class="hero"><div class="bar"></div><h1>F1 Strategy Analyzer</h1></div>', unsafe_allow_html=True)
st.markdown(
    f'<p class="sub">Tire-degradation model · pit-window optimizer · Monte-Carlo robustness · undercut calculator · {race}</p>',
    unsafe_allow_html=True,
)

tab_lab, tab_race, tab_under, tab_model = st.tabs(["🎯 Strategy Lab", "🏎️ Race overview", "⚔️ Undercut / overcut", "📈 Model & backtest"])

# ------------------------------------------------------------------ strategy lab
with tab_lab:
    drivers = sorted(laps["Driver"].unique())
    stops = first_stops(laps).set_index("Driver") if not first_stops(laps).empty else pd.DataFrame()
    c1, c2, c3 = st.columns([1, 2, 1])
    driver = c1.selectbox("Driver", drivers, index=drivers.index("VER") if "VER" in drivers else 0)
    current_lap = c2.slider("Race situation: current lap (0 = before the start)", 0, total_laps - 8, 0)
    pick = c3.selectbox("Tire after the stop", ["Best of all", *DRY_COMPOUNDS])

    d = laps[laps["Driver"] == driver].sort_values("LapNumber")
    row = d.iloc[0] if current_lap == 0 else (d[d["LapNumber"] == current_lap].iloc[0] if (d["LapNumber"] == current_lap).any() else d[d["LapNumber"] <= current_lap].iloc[-1])
    compound = row["Compound"]
    age = 0 if current_lap == 0 else int(row["TyreLife"]) if pd.notna(row["TyreLife"]) else current_lap

    if compound not in DRY_COMPOUNDS:
        st.warning(f"{driver} is on {compound} tires here; this dry-tire model does not apply. Move the lap slider.")
    else:
        can_cal = current_lap >= 15
        options = ["Circuit prior + in-race blend", "Circuit prior (before the race)", "Calibrated to this race", "Pooled model"]
        choice = st.radio(
            "Tire model", options, horizontal=True, index=0 if can_cal else 1,
            help="Pooled: one model for all tracks. Circuit prior: scaled by how this circuit wore tires in other races "
                 "(uses no laps from this race). Calibrated: scaled from this race's laps up to the current lap (needs lap 15+). "
                 "Blend: the average of the two, which scored best in the backtest.",
        )
        prior = get_prior(race)
        observed = pooled.scales(laps, max_lap=current_lap) if can_cal else None
        if choice in (options[0], options[2]) and observed is None:
            st.caption("In-race calibration needs lap 15 or later; using the circuit prior until then.")
        if choice == options[3]:
            model = pooled
        elif choice == options[2]:
            model = pooled if observed is None else pooled.scaled(*observed)
        elif choice == options[1]:
            model = prior.apply(pooled, race)
        else:
            model = prior.blend(pooled, race, observed)
        n_hist = len(prior.seen.get(circuit_of(race), []))
        st.caption(f"{circuit_of(race)}: {n_hist} other race{'s' if n_hist != 1 else ''} of this circuit in the training data"
                   f"{'' if n_hist else ' (the circuit prior equals the pooled model)'}.")
        used = tuple(sorted((set(d.loc[d["LapNumber"] <= max(current_lap, 1), "Compound"].dropna()) & set(DRY_COMPOUNDS)) - {compound}))
        sit = Situation(compound=compound, tire_age=age, current_lap=current_lap, total_laps=total_laps, pit_loss=pit_loss, compounds_used=used)
        try:
            best = best_one_stop(model, sit, DRY_COMPOUNDS if pick == "Best of all" else (pick,))
            det = evaluate_one_stop(model, sit, best["compound"])
            lo, hi = pit_window(det, 0.5)
            mc = simulate_pit_window(model, sit, best["compound"], MCConfig(n_sims=4000, wear_sigma=wear_sigma, sc_prob=sc_prob), life=get_life(race))
            robust = robust_pit_lap(mc)
            actual = int(stops.loc[driver, "FirstPitLap"]) if (len(stops) and driver in stops.index and current_lap == 0) else None

            st.markdown(
                f"**{driver}** on {chip(compound)} · tire age {age} · lap {current_lap} of {total_laps} &nbsp;→&nbsp; stop for {chip(best['compound'])}",
                unsafe_allow_html=True,
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(kpi("Optimal pit lap", f"Lap {best['pit_lap']}", "deterministic optimum", hot=True), unsafe_allow_html=True)
            k2.markdown(kpi("Robust pit lap", f"Lap {robust}", "best expected time under uncertainty"), unsafe_allow_html=True)
            k3.markdown(kpi("Flexible window", f"L{lo}–L{hi}", f"{hi - lo + 1} laps within 0.5 s of optimal"), unsafe_allow_html=True)
            k4.markdown(kpi("Team actually pitted", f"Lap {actual}" if actual else "n/a", "first stop, from timing data" if actual else "set lap to 0 to compare"), unsafe_allow_html=True)

            st.plotly_chart(charts.pit_window_figure(det, mc, best["pit_lap"], robust, actual), width="stretch")
            st.caption(
                "Red: time lost versus the best pit lap under the model. Dashed and shaded: across thousands of simulated races (uncertain wear, possible safety car), "
                "the average and the 10th-90th percentile of regret, i.e. seconds lost versus the best lap of that same race. A flat curve means the timing is forgiving. The robust lap differs from the optimal one because it adds a tire cliff past each compound's usable life (an assumption, not a fit) and lets the team pit under a safety car."
            )
        except ValueError as e:
            st.info(str(e))

        with st.expander("Model vs reality: this driver's actual lap times and the model's per-stint prediction", expanded=True):
            st.plotly_chart(charts.stint_pace_figure(model, d), width="stretch")
            st.caption("Dots are clean green-flag laps. Lines are the model's prediction for each stint, anchored on the stint's first three laps only.")


    with st.expander("One stop or two? (pre-race plan with tire-life limits)", expanded=False):
        life = get_life(race)
        plan_model = get_prior(race).apply(pooled, race)
        options = []
        for start in DRY_COMPOUNDS:
            sit0 = Situation(start, 0, 0, total_laps, pit_loss, max_stint=life)
            plan = best_strategy(plan_model, sit0)
            for kind in ("one_stop", "two_stop"):
                if plan[kind]:
                    options.append({"Start": start, "Stops": 1 if kind == "one_stop" else 2, "Plan": (
                        f"{start} → {plan[kind]['compound']} (lap {plan[kind]['pit_lap']})" if kind == "one_stop" else
                        f"{start} → {plan[kind]['compounds'][0]} (lap {plan[kind]['pit_laps'][0]}) → {plan[kind]['compounds'][1]} (lap {plan[kind]['pit_laps'][1]})"),
                        "Time lost vs reference (s)": round(plan[kind]["time_lost"], 1)})
        st.caption("Usable laps per tire here, learned from how long teams actually ran each compound at other races (90th percentile, scaled by this circuit's wear): "
                   + ", ".join(f"{c} {n}" for c, n in life.items()) + ".")
        if options:
            table = pd.DataFrame(options).sort_values("Time lost vs reference (s)").reset_index(drop=True)
            st.dataframe(table, hide_index=True, width="stretch")
            st.markdown(f"Model's pick: **{table.iloc[0]['Stops']}-stop**, {table.iloc[0]['Plan']}.")
        else:
            st.info("No one- or two-stop plan fits within these tire lives; a three-stop race would be needed.")
        st.caption("Without the tire-life limits the model prefers one stop in every race, because its wear curve is smooth and has no cliff. "
                   "With them it picks the stop count correctly in about 74% of backtested races, barely above always guessing \"two or more\" (70%): "
                   "treat this as a sanity check on the plan, not a forecast.")

# ------------------------------------------------------------------ race overview
with tab_race:
    all_d = sorted(laps["Driver"].unique())
    picked = st.multiselect("Drivers", all_d, default=all_d[:10])
    if picked:
        st.markdown("#### Tire strategies")
        st.plotly_chart(charts.tyre_strategy_figure(laps, picked), width="stretch")
        st.markdown("#### Clean lap times")
        st.plotly_chart(charts.lap_times_figure(laps, picked[:6]), width="stretch")
        st.caption("Lap-time chart shows the first six selected drivers to stay readable.")

# ------------------------------------------------------------------ undercut / overcut
with tab_under:
    st.markdown("#### Does stopping first beat staying out?")
    a, b, c, e = st.columns(4)
    r_comp = a.selectbox("Rival's current tire", DRY_COMPOUNDS, index=1)
    r_age = b.slider("Rival's tire age", 1, 40, 18)
    n_comp = c.selectbox("Your fresh tire", DRY_COMPOUNDS, index=2)
    delay = e.slider("Rival stays out (laps)", 1, 5, 2)
    g = undercut_gain(pooled, r_comp, r_age, n_comp, delay)
    k1, k2 = st.columns(2)
    k1.markdown(kpi("Undercut gain", f"{g:+.2f} s", "works if the gap to the rival is smaller than this", hot=g > 0), unsafe_allow_html=True)
    k2.markdown(kpi("Overcut gain (car staying out)", f"{overcut_gain(pooled, r_comp, r_age, n_comp, delay):+.2f} s", "mirror image: positive means fresh tires weren't worth it"), unsafe_allow_html=True)
    st.plotly_chart(charts.undercut_heatmap(lambda age_, k: undercut_gain(pooled, r_comp, age_, n_comp, k), range(1, 41), range(1, 6)), width="stretch")
    st.caption("Older rival tires and a longer wait make the undercut stronger. Both cars pay the same pit loss, so it cancels; the gain is the pace gap while stops are staggered.")

# ------------------------------------------------------------------ model & backtest
with tab_model:
    m1, m2 = st.columns([3, 2])
    with m1:
        st.markdown("#### Fitted degradation curves")
        st.plotly_chart(charts.degradation_figure(pooled), width="stretch")
    with m2:
        st.markdown("#### Parameters")
        st.dataframe(
            pd.DataFrame(pooled.compounds).T.rename(columns={"offset": "Pace offset (s)", "a": "Wear a (s/lap)", "b": "Wear b (s/lap²)"}),
            width="stretch",
        )
        st.markdown(f"Fuel effect **{pooled.fuel_per_lap:+.3f} s/lap**. Fit on **{pooled.n_laps:,}** clean laps.")
        st.markdown('<p class="note">Bounds enforce physics: tires never get faster with age, SOFT ≤ MEDIUM ≤ HARD when new.</p>', unsafe_allow_html=True)

    bt = Path(__file__).parent / "results" / "backtest.json"
    if bt.exists():
        res = json.loads(bt.read_text())
        o, iv = res["overall"], res["intervals"]
        t, pit = iv["tire"], iv["pit"]
        st.markdown(f"#### Leave-one-race-out backtest · {o['n_races']} dry races · {o['n_scored_laps']:,} held-out laps")
        k1, k2, k3 = st.columns(3)
        g = t["gain_blend_vs_flat_pct"]
        k1.markdown(kpi("Best model: prior + in-race blend", f"{o['tire_rmse_s']['blend']:.2f} s", f"RMSE vs {o['tire_rmse_s']['flat']:.2f} s for a flat baseline", hot=True), unsafe_allow_html=True)
        k2.markdown(kpi("Error reduction", f"{g['value']:.0f}%", f"95% interval {g['lo']:.0f}% to {g['hi']:.0f}% (resampling races)"), unsafe_allow_html=True)
        k3.markdown(kpi("Pit-call edge", f"{-pit['optimizer_minus_midrace']['value']:.1f} laps", "vs mid-race; interval includes zero"), unsafe_allow_html=True)
        st.plotly_chart(charts.interval_figure(t, pit), width="stretch")
        st.markdown(
            "**How to read this.** Intervals come from resampling whole *races*, because a new race is what the model has to generalise to. "
            "Only the blend's interval stays above zero. The pooled model alone is indistinguishable from a flat baseline, and in-race "
            "calibration alone is noisy. What works is combining what this circuit did in other seasons with what the first 20 laps say. "
            "On the pit call, the optimizer is about a lap closer than pitting at mid-race, but the interval spans zero, so I do not claim an edge: "
            "the time-loss curve is flat (median "
            f"{o['median_half_second_pit_window_laps']:.0f}-lap window within 0.5 s of the best lap), so the exact lap is not determined by tire wear alone."
        )
        sc = res.get("stop_count")
        if sc:
            acc = sc["accuracy"]
            st.markdown(
                f"**Stop count.** Without tire-life limits the optimizer plans one stop in every race and is right in {acc['optimizer_unconstrained']['value']:.0%} of them "
                f"(teams stopped twice or more in {sc['share_two_plus_stops']:.0%}). With limits learned from other races it is right in **{acc['optimizer_with_tire_life']['value']:.0%}**, "
                f"but guessing the majority class scores {acc['majority_of_training_races']['value']:.0%}, so this is a sanity check, not an edge."
            )
        with st.expander("Per-race errors and the cross-season test"):
            st.plotly_chart(charts.backtest_figure(o, res["races"]), width="stretch")
            for name, label in (("train_other_test_2023", "Trained on 2022, tested on 2023"), ("train_other_test_2022", "Trained on 2023, tested on 2022")):
                x = res["cross_season"][name]
                r = x["tire_rmse_s"]
                st.markdown(f"**{label}** ({x['n_races']} races): flat {r['flat']:.2f} s · pooled {r['pooled']:.2f} · circuit prior {r['circuit_prior']:.2f} · calibrated {r['calibrated']:.2f} · **blend {r['blend']:.2f}**")

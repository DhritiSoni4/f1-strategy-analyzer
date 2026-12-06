# F1 Strategy Analyzer

[![CI](https://github.com/DhritiSoni4/f1-strategy-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/DhritiSoni4/f1-strategy-analyzer/actions/workflows/ci.yml)
**[Live demo](https://f1-strategy-analyzer-hhtndavspvpsiub8vbakh6.streamlit.app)** · [Code](https://github.com/DhritiSoni4/f1-strategy-analyzer)

Race-strategy modeling on real Formula 1 timing data ([FastF1](https://docs.fastf1.dev/), 2022-2023 seasons):
a fuel-corrected **tire-degradation model**, a **pit-window optimizer**, **Monte-Carlo** robustness analysis
(uncertain wear, safety cars), an **undercut/overcut calculator**, and a **leave-one-race-out backtest**,
served in a Streamlit app.

The point of the project is less the app than the evaluation: every claim below is measured on a race the
model never saw during fitting, and the limits are stated next to the results.

## Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The hosted version above runs this same app. The lap data is bundled (`data/laps.csv.gz`, under 100 KB), so the app runs offline with no FastF1 download.
To host it for free, push the repo and create an app on [Streamlit Community Cloud](https://share.streamlit.io) with
`app.py` as the entry point.

**Try this (about 2 minutes):**
1. **Strategy Lab**, Bahrain, VER, lap 0: the optimizer recommends lap 22, the team pitted on lap 14. The chart shows why that
   is not a big loss: the pit window is flat, with an expected regret of only a few seconds across laps ~17-27.
2. Drag the lap slider to 25 and switch calibration on: the model rescales to this race's wear using only laps already run.
3. **Race overview**: every driver's tire strategy and clean lap times.
4. **Undercut / overcut**: how much an early stop gains as the rival's tires age.
5. **Model & backtest**: fitted curves and the leave-one-race-out results, including where the model does not beat the baselines.

![Pit window](docs/img/pit_window.png)
![Model vs reality](docs/img/model_vs_reality.png)
![Backtest](docs/img/backtest.png)

## What it does

| Component | What it answers | Code |
|---|---|---|
| Tire model | How much slower does each compound get per lap of age, after removing fuel burn and driver/car pace? | [`tire_model.py`](f1strategy/tire_model.py) |
| In-race calibration | Wear differs a lot by circuit. Rescale the model from the laps already run, as a pit wall would. | `DegradationModel.calibrate` |
| Pit optimizer | For every possible pit lap, total remaining time with a stop (pit loss + old-tire stint + fresh-tire stint). Enforces the two-compound rule. | [`optimizer.py`](f1strategy/optimizer.py) |
| Monte-Carlo | How good is each pit lap when wear is uncertain and a safety car may cut the pit loss? | [`montecarlo.py`](f1strategy/montecarlo.py) |
| Undercut / overcut | Seconds gained by pitting `k` laps before a rival | [`undercut.py`](f1strategy/undercut.py) |
| Backtest | How wrong is all of the above on held-out races? | [`backtest.py`](f1strategy/backtest.py) |

## Method

**Data.** Lap tables from FastF1 for ten dry races across two seasons: 2022 (Bahrain, Silverstone, Monza, Abu Dhabi) and
2023 (Bahrain, Australia, Monaco, Silverstone, Monza, Abu Dhabi). 2024 races are listed in `RACES` too but FastF1 now
requires a Formula 1 account for that data; see "Adding 2024" below. A lap is used for modeling only if it is a representative green-flag racing lap: accurate per FastF1,
track status green, not lap 1, not a pit in/out lap, dry compound, and within 104% of the driver's median clean lap
(this removes safety-car restarts and incidents that are still flagged green). About 8,500 clean laps remain.

**Tire model.** Lap time is

```
lap_time = base[race, driver] + fuel * lap_number + offset[compound] + a[compound] * age + b[compound] * age^2
```

fit jointly with bounded least squares (`scipy.optimize.lsq_linear`). The per-driver, per-race baseline absorbs
car, driver and track differences; bounds encode physics (fuel burn makes the car faster, tires never get faster
with age, SOFT is faster than MEDIUM is faster than HARD when new). The fit gives a fuel effect of about
-0.057 s/lap.

**Optimizer.** Fuel and base pace are identical across candidate strategies over the same laps, so they cancel.
The optimizer minimizes tire pace + wear + pit loss, where pit loss is **estimated from the data** per race
(median of in-lap + out-lap minus two local clean laps, over green-flag stops: 20-25 s across the ten races).

**Monte-Carlo.** 4,000 simulated races per window: log-normal wear multiplier and a safety car with probability 0.45
that makes stops in its window cost 45% of normal. The headline output is *regret*: seconds lost versus the best pit lap
of the same simulated race (mean and P10-P90), plus how often each pit lap is the best. A wear multiplier shifts every
lap equally, so it cancels out of regret, which is why regret, not total time, is what's plotted.

## Results (leave-one-race-out, 2022-2023)

Each race is held out in turn; the model is fit on the other nine.

**Tire model: predicting the rest of a stint.** Given the first 3 clean laps of a stint, predict the remaining laps
(only laps after lap 20 are scored; 4,735 laps). `calibrated` rescales fuel and wear using only laps 1-20 of the
held-out race.

| Predictor | RMSE (s) | MAE (s) |
|---|---|---|
| Flat (lap times stay at anchor level) | 1.152 | 0.839 |
| Fuel trend only | 1.229 | 0.905 |
| Pooled model (fit on the other 9 races) | 1.145 | 0.851 |
| **Calibrated model** | **0.888** | **0.631** |

Calibration cuts error by about 23% against the flat baseline. Per race (RMSE, calibrated vs flat): 2022 Bahrain 0.69 vs 1.12,
Silverstone 0.70 vs 0.89, Monza 0.70 vs 0.78, Abu Dhabi 0.99 vs 0.89; 2023 Bahrain 0.66 vs 0.78, Australia 0.76 vs 1.84,
Monaco 1.68 vs 1.97, Silverstone 0.62 vs 0.82, Monza 0.60 vs 0.61, Abu Dhabi 0.57 vs 0.56. It wins clearly at six
circuits, ties at three, and loses at 2022 Abu Dhabi.

The **pooled** model alone does *not* beat the flat baseline (1.145 vs 1.152). Wear varies too much between circuits for one set
of parameters to transfer, which is why in-race calibration matters.

**Pit call: one-stop drivers, green-flag stop.** 44 driver-races. Given only the start tire and race length:

| Predictor | Mean abs. error vs the lap actually pitted |
|---|---|
| Pit at the average fraction of race distance | 8.4 laps |
| Pit at mid-race | 7.3 laps |
| Optimizer | 6.8 laps |

The optimizer is ahead of both baselines on this sample, but by under a lap with 44 driver-races, so treat it as
"not worse", not as a proven edge. The median time-loss curve is flat, with a 7-lap window of pit laps within 0.5 s of the
optimum, so the exact argmin is not well determined by tire wear alone. Real stops are also decided by traffic, track
position and safety cars, which this model does not see. The Monte-Carlo module exists to make that flatness visible
rather than hide it behind a single lap.

## Limitations

- Ten races from two seasons. Parameters are not claimed to generalize to other regulations or tire compounds.
- One-stop optimizer only. The optimizer does not model traffic, DRS trains, fuel-saving or rival reactions.
- The undercut calculator uses the pace difference only, with equal pit loss for both cars; it ignores out-lap traffic.
- Monte-Carlo safety-car and wear-uncertainty parameters are assumptions, not fitted.
- Dry compounds only (wet and intermediate laps are excluded).
- The pit-loss estimate has about 1 s of method error (the car changes tire at the stop).

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py                    # interactive app (uses bundled data)
python -m f1strategy.data               # rebuild data/laps.csv.gz from FastF1
python -m f1strategy.fit                # refit the model -> model/degradation.json
python -m f1strategy.backtest           # reproduce the results above -> results/
python -m scripts.export_figures        # regenerate docs/img/*.png
pytest                                  # 32 tests, no network needed
```

FastF1 downloads race data on first use and caches it in `cache/` (git-ignored, ~1 GB for ten races).
The app and tests do not need it.

## Layout

```
f1strategy/
  data.py         FastF1 -> tidy lap table, clean-lap rules, pit-loss estimate
  tire_model.py   fuel-corrected degradation model, fit + calibrate + JSON I/O
  optimizer.py    one-stop pit-window optimizer
  montecarlo.py   robustness under uncertain wear and safety cars
  undercut.py     undercut / overcut gain
  backtest.py     leave-one-race-out evaluation
  charts.py       interactive Plotly figures
app.py            Streamlit app
data/             bundled clean lap table (CSV.gz)
model/            fitted parameters (JSON)
results/          backtest output (JSON, CSV)
docs/img/         README images (scripts/export_figures.py)
tests/            pytest, synthetic data with known ground truth
```

## Tests

The tests generate synthetic races from known parameters and check that the fit recovers them, that the optimizer
respects the rules of racing (two compounds, minimum stint length) and basic monotonicity (more wear pulls the stop
earlier), that the Monte-Carlo is reproducible and reduces to the deterministic optimizer when noise is removed, and
that the pit-loss estimator recovers a known value.

### Adding 2024

FastF1 3.10 needs a Formula 1 account to fetch 2024 timing data. With your own login (never commit it):

```bash
export F1_USERNAME=you@example.com F1_PASSWORD=...
python -m f1strategy.data && python -m f1strategy.fit && python -m f1strategy.backtest
```

The four 2024 races already in `RACES` (Bahrain, Spain, Monza, Abu Dhabi) are then included, and the bundle, model and
results regenerate. Races that cannot be fetched are skipped with a printed warning, never silently.

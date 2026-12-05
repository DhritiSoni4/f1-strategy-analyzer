"""Load FastF1 race sessions into a tidy lap table and estimate per-race pit-stop loss."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
OUTLIER_RATIO = 1.04  # laps slower than 104% of the driver's median clean lap are not representative

# Races used for fitting and backtesting (2023 season, all dry-compound races).
RACES: list[tuple[int, str]] = [
    (2023, "Bahrain"),
    (2023, "Australia"),
    (2023, "Monaco"),
    (2023, "Silverstone"),
    (2023, "Monza"),
    (2023, "Abu Dhabi"),
]

DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "cache"


def load_session(year: int, race: str, cache_dir: str | Path = DEFAULT_CACHE):
    """Load a race session through FastF1's on-disk cache (telemetry skipped for speed)."""
    import fastf1

    logging.getLogger("fastf1").setLevel(logging.ERROR)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    session = fastf1.get_session(year, race, "R")
    session.load(telemetry=False, weather=False, messages=False)
    return session


def laps_table(session, race_label: str) -> pd.DataFrame:
    """Tidy lap table for one race.

    A lap is flagged ``Clean`` when it is a representative green-flag racing lap:
    FastF1 marks it accurate, track status is green throughout, it is not the
    first lap, not a pit in/out lap, not deleted, runs on a dry compound, and is within
    ``OUTLIER_RATIO`` of the driver's median clean lap (drops slow laps from traffic,
    off-track moments and safety-car restarts that FastF1 still marks green).
    """
    raw = session.laps
    df = pd.DataFrame(
        {
            "Race": race_label,
            "Driver": raw["Driver"].values,
            "Stint": raw["Stint"].values,
            "LapNumber": raw["LapNumber"].values,
            "LapTime": raw["LapTime"].dt.total_seconds().values,
            "Compound": raw["Compound"].values,
            "TyreLife": raw["TyreLife"].values,
            "PitIn": raw["PitInTime"].notna().values,
            "PitOut": raw["PitOutTime"].notna().values,
            "TrackStatus": raw["TrackStatus"].astype(str).values,
            "IsAccurate": raw["IsAccurate"].fillna(False).astype(bool).values,
            "Deleted": raw["Deleted"].fillna(False).astype(bool).values,
        }
    )
    df["Clean"] = (
        df["IsAccurate"]
        & ~df["Deleted"]
        & (df["TrackStatus"] == "1")
        & ~df["PitIn"]
        & ~df["PitOut"]
        & (df["LapNumber"] > 1)
        & df["Compound"].isin(DRY_COMPOUNDS)
        & df["LapTime"].notna()
        & df["TyreLife"].notna()
    )
    median = df.loc[df["Clean"]].groupby("Driver")["LapTime"].transform("median")
    df.loc[median.index, "Clean"] = df.loc[median.index, "LapTime"] <= OUTLIER_RATIO * median
    return df


def load_races(races: list[tuple[int, str]] | None = None, cache_dir: str | Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Concatenate the lap tables of several races. ``Race`` is e.g. ``"2023 Bahrain"``."""
    frames = []
    for year, name in races or RACES:
        session = load_session(year, name, cache_dir)
        frames.append(laps_table(session, f"{year} {name}"))
    return pd.concat(frames, ignore_index=True)


def estimate_pit_loss(laps: pd.DataFrame, window: int = 6) -> float:
    """Time lost to a green-flag pit stop, in seconds, for one race.

    For every stop where the in-lap and the following out-lap were both under green,
    loss = (in-lap + out-lap) - 2 x the driver's median clean lap within ``window`` laps of the stop
    (a local reference, so fuel burn and track evolution over the race don't bias it).
    The race estimate is the median over all such stops, which is robust to slow stops.
    """
    losses = []
    for _, d in laps.groupby("Driver"):
        d = d.sort_values("LapNumber")
        clean = d.loc[d["Clean"], ["LapNumber", "LapTime"]]
        by_lap = d.set_index("LapNumber")
        for lap in d.loc[d["PitIn"], "LapNumber"]:
            nxt = lap + 1
            if nxt not in by_lap.index:
                continue
            a, b = by_lap.loc[lap], by_lap.loc[nxt]
            if not (a["TrackStatus"] == "1" and b["TrackStatus"] == "1" and b["PitOut"]):
                continue
            if pd.isna(a["LapTime"]) or pd.isna(b["LapTime"]):
                continue
            near = clean.loc[(clean["LapNumber"] - lap).abs() <= window, "LapTime"]
            if len(near) < 3:
                continue
            losses.append(a["LapTime"] + b["LapTime"] - 2 * near.median())
    if not losses:
        raise ValueError("no green-flag pit stops found to estimate pit loss")
    return float(np.median(losses))


def first_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per (race, driver): starting compound, first pit lap, and whether that stop was under green."""
    rows = []
    for (race, driver), d in laps.groupby(["Race", "Driver"]):
        d = d.sort_values("LapNumber")
        start = d.loc[d["Stint"] == d["Stint"].min()]
        pits = d.loc[d["PitIn"]]
        if start.empty or pits.empty or start["Compound"].iloc[0] not in DRY_COMPOUNDS:
            continue
        stop = pits.iloc[0]
        rows.append(
            {
                "Race": race,
                "Driver": driver,
                "StartCompound": start["Compound"].iloc[0],
                "StartAge": float(start["TyreLife"].iloc[0]) if pd.notna(start["TyreLife"].iloc[0]) else 1.0,
                "FirstPitLap": int(stop["LapNumber"]),
                "GreenStop": stop["TrackStatus"] == "1",
                "NumStops": int(d["PitIn"].sum()),
                "RaceLaps": int(d["LapNumber"].max()),
            }
        )
    return pd.DataFrame(rows)


BUNDLE = Path(__file__).resolve().parent.parent / "data" / "laps_2023.csv.gz"


def export_bundle(path: str | Path = BUNDLE) -> Path:
    """Write the lap table for ``RACES`` to a small compressed CSV so the app runs without FastF1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    load_races(RACES).to_csv(path, index=False, compression="gzip")
    return path


def load_laps(prefer_bundle: bool = True) -> pd.DataFrame:
    """Lap table from the bundled CSV when present (fast, no network), else straight from FastF1."""
    if prefer_bundle and BUNDLE.exists():
        df = pd.read_csv(BUNDLE)
        for col in ("PitIn", "PitOut", "IsAccurate", "Deleted", "Clean"):
            df[col] = df[col].astype(bool)
        df["TrackStatus"] = df["TrackStatus"].astype(str)
        return df
    return load_races(RACES)


if __name__ == "__main__":
    print("wrote", export_bundle())

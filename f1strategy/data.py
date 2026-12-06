"""Load FastF1 race sessions into a tidy lap table and estimate per-race pit-stop loss."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
OUTLIER_RATIO = 1.04  # laps slower than 104% of the driver's median clean lap are not representative

# Short, stable race labels (the "Race" column is e.g. "2023 Silverstone"). Anything not listed uses the
# event name without " Grand Prix".
LABELS = {
    "British": "Silverstone", "Italian": "Monza", "Australian": "Australia", "Spanish": "Spain",
    "Austrian": "Austria", "Canadian": "Canada", "Hungarian": "Hungary", "Belgian": "Belgium",
    "Dutch": "Netherlands", "Japanese": "Japan", "French": "France", "Saudi Arabian": "Saudi Arabia",
    "Emilia Romagna": "Imola", "São Paulo": "Sao Paulo", "United States": "United States",
}
SEASONS = (2022, 2023)  # 2024 timing needs a Formula 1 account (see README)
MAX_WET_SHARE = 0.05  # a race is "dry" if under 5% of its laps were run on intermediates or wets


def label_for(event_name: str) -> str:
    short = event_name.removesuffix(" Grand Prix")
    return LABELS.get(short, short)


def season_schedule(year: int) -> list[tuple[int, str]]:
    """(round number, label) for every race of a season."""
    import fastf1

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return [(int(r["RoundNumber"]), label_for(r["EventName"])) for _, r in schedule.iterrows()]


DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "cache"


def load_session(year: int, race: str, cache_dir: str | Path = DEFAULT_CACHE):
    """Load a race session through FastF1's on-disk cache (telemetry skipped for speed)."""
    import fastf1

    logging.getLogger("fastf1").setLevel(logging.ERROR)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    rounds = {label: rnd for rnd, label in season_schedule(year)}
    session = fastf1.get_session(year, rounds.get(race, race), "R")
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


def load_races(races: list[tuple[int, str]], cache_dir: str | Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Concatenate the lap tables of several races. ``Race`` is e.g. ``"2023 Bahrain"``.

    FastF1 (3.10+) needs a Formula 1 account for recent seasons' timing data: set ``F1_USERNAME`` and
    ``F1_PASSWORD``. A race whose timing data cannot be fetched is skipped with a warning rather than
    silently producing an empty table, and the bundle records which races it holds.
    """
    frames = []
    for year, name in races:
        try:
            session = load_session(year, name, cache_dir)
            frames.append(laps_table(session, f"{year} {name}"))
        except Exception as exc:  # fastf1 raises DataNotLoadedError when the source refuses us
            print(f"skipped {year} {name}: {type(exc).__name__} (set F1_USERNAME / F1_PASSWORD for 2024)")
    if not frames:
        raise RuntimeError("no race could be loaded")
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


BUNDLE = Path(__file__).resolve().parent.parent / "data" / "laps.csv.gz"


def wet_share(table: pd.DataFrame) -> float:
    """Fraction of a race's laps run on intermediates or full wets."""
    known = table["Compound"].notna()
    return float(table.loc[known, "Compound"].isin(("INTERMEDIATE", "WET")).mean()) if known.any() else 1.0


MANIFEST = BUNDLE.with_name("manifest.json")


def build_bundle(seasons: tuple[int, ...] = SEASONS, path: str | Path = BUNDLE, patience: int = 3) -> Path:
    """Download every race of ``seasons``, keep the dry ones, write one compressed lap table.

    Resumable: races already in the bundle are kept, races found to be wet are remembered in the manifest and
    never re-fetched, and failures (API rate limits, transient errors) are retried after a cooldown, up to
    ``patience`` rounds. ``manifest.json`` records which races were kept, wet or failed.
    """
    import json
    import time

    path = Path(path)
    have = pd.read_csv(path) if path.exists() else pd.DataFrame()
    frames = {tag: g for tag, g in have.groupby("Race")} if len(have) else {}
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    wet = dict(manifest.get("wet", {}))

    for attempt in range(patience):
        failed: dict[str, str] = {}
        for year in seasons:
            for _, label in season_schedule(year):
                tag = f"{year} {label}"
                if tag in frames or tag in wet:
                    continue
                try:
                    table = laps_table(load_session(year, label), tag)
                except Exception as exc:
                    failed[tag] = type(exc).__name__
                    continue
                share = wet_share(table)
                if share > MAX_WET_SHARE:
                    wet[tag] = round(share, 2)
                    print(f"wet     {tag}: {share:.0%} of laps on inters/wets", flush=True)
                else:
                    frames[tag] = table
                    print(f"kept    {tag}: {int(table['Clean'].sum())} clean laps", flush=True)
        if not any(v == "RateLimitExceededError" for v in failed.values()) or attempt == patience - 1:
            break  # login failures will not fix themselves; only API rate limits are worth waiting out
        print(f"{len(failed)} races failed ({', '.join(sorted(set(failed.values())))}); cooling down 10 min", flush=True)
        time.sleep(600)

    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(frames)
    pd.concat([frames[t] for t in ordered], ignore_index=True).to_csv(path, index=False, compression="gzip")
    note = "DataNotLoadedError = FastF1 needs a Formula 1 login (F1_USERNAME / F1_PASSWORD) for races not yet cached"
    MANIFEST.write_text(json.dumps({"kept": ordered, "wet": wet, "failed": failed, "note": note}, indent=2))
    print(f"kept {len(ordered)}, wet {len(wet)}, failed {len(failed)}")
    return path


def load_laps() -> pd.DataFrame:
    """The bundled lap table (fast, no network). Rebuild it with ``python -m f1strategy.data``."""
    df = pd.read_csv(BUNDLE)
    for col in ("PitIn", "PitOut", "IsAccurate", "Deleted", "Clean"):
        df[col] = df[col].astype(bool)
    df["TrackStatus"] = df["TrackStatus"].astype(str)
    return df


if __name__ == "__main__":
    print("wrote", build_bundle())

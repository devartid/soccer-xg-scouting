"""Download and cache StatsBomb open data for the four 2015/16 league seasons.

Run from the repo root:

    python -m src.load_data

The first run makes one API call per match (about 1,500) and saves each match's
events to data/raw/events/<match_id>.parquet. Later runs read from that cache.
It then builds two tables in data/cache/:

    shots.parquet    one row per shot, with the fields the xG model needs
    minutes.parquet    minutes played by each player in each match
    positions.parquet  each player's most common position
    player_names.parquet  each player's common name (e.g. "Cristiano Ronaldo") and nationality

Lineups (for common names) are cached the same way, in data/raw/lineups/.
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*credentials.*")  # statsbombpy nags about the free tier
from statsbombpy import sb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
EVENTS_DIR = RAW_DIR / "events"
LINEUPS_DIR = RAW_DIR / "lineups"
CACHE_DIR = ROOT / "data" / "cache"
MATCHES_PATH = RAW_DIR / "matches.parquet"
SHOTS_PATH = CACHE_DIR / "shots.parquet"
MINUTES_PATH = CACHE_DIR / "minutes.parquet"
POSITIONS_PATH = CACHE_DIR / "positions.parquet"
PLAYER_NAMES_PATH = CACHE_DIR / "player_names.parquet"

SEASON = "2015/2016"
LEAGUES = ["Premier League", "La Liga", "Serie A", "Ligue 1"]

# Columns stored as JSON text in the cache because Parquet can't hold mixed nested objects
JSON_COLUMNS = ["location", "shot_end_location", "shot_freeze_frame", "tactics"]

# Shot flags: StatsBomb only includes the column when at least one shot in the match has it
SHOT_FLAGS = [
    "under_pressure",
    "shot_first_time",
    "shot_one_on_one",
    "shot_open_goal",
    "shot_follows_dribble",
    "shot_aerial_won",
]

# Fields from the key pass that features.py uses to work out the assist type
KEY_PASS_FIELDS = [
    "player",
    "player_id",
    "pass_cross",
    "pass_cut_back",
    "pass_through_ball",
    "pass_technique",
    "pass_type",
    "pass_height",
]

RED_CARDS = {"Red Card", "Second Yellow"}


# ---------------------------------------------------------------------------
# Matches
# ---------------------------------------------------------------------------

def load_matches(refresh: bool = False) -> pd.DataFrame:
    """Match list for the four seasons, looked up by name with sb.competitions()."""
    if MATCHES_PATH.exists() and not refresh:
        return pd.read_parquet(MATCHES_PATH)

    comps = sb.competitions()
    comps = comps[(comps.season_name == SEASON) & comps.competition_name.isin(LEAGUES)]
    missing = set(LEAGUES) - set(comps.competition_name)
    if missing:
        raise ValueError(f"Not found in StatsBomb open data: {missing}")

    keep = ["match_id", "match_date", "match_week", "competition", "season",
            "home_team", "away_team", "home_score", "away_score"]
    frames = []
    for _, c in comps.iterrows():
        m = sb.matches(competition_id=c.competition_id, season_id=c.season_id)
        m["competition"] = c.competition_name
        m["season"] = c.season_name
        frames.append(m[keep])
    matches = pd.concat(frames, ignore_index=True).sort_values(["competition", "match_date"])

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(MATCHES_PATH, index=False)
    return matches


# ---------------------------------------------------------------------------
# Event cache
# ---------------------------------------------------------------------------

def _to_parquet_safe(events: pd.DataFrame) -> pd.DataFrame:
    """Make every object column Parquet-friendly: nested lists/dicts become JSON text, NaN becomes None."""
    out = events.copy()
    for col in out.columns[out.dtypes == object]:
        out[col] = [
            json.dumps(v) if isinstance(v, (list, dict))
            else None if (isinstance(v, float) and np.isnan(v))
            else v
            for v in out[col]
        ]
    return out


def _from_cache(events: pd.DataFrame) -> pd.DataFrame:
    """Undo the JSON encoding for the nested columns we use."""
    for col in JSON_COLUMNS:
        if col in events:
            events[col] = [json.loads(v) if isinstance(v, str) else None for v in events[col]]
    return events


def _event_path(match_id: int) -> Path:
    return EVENTS_DIR / f"{match_id}.parquet"


def _download_match(match_id: int, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            events = sb.events(match_id=match_id)
            _to_parquet_safe(events).to_parquet(_event_path(match_id), index=False)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def cache_events(match_ids, workers: int = 8) -> None:
    """Download every match not already cached. Safe to stop and re-run: it picks up where it left off."""
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [m for m in match_ids if not _event_path(m).exists()]
    print(f"{len(match_ids) - len(todo)} matches cached, {len(todo)} to download")
    if not todo:
        return

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_match, m): m for m in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:
                failed.append(futures[fut])
                print(f"  match {futures[fut]} failed: {exc}")
            if i % 100 == 0 or i == len(todo):
                print(f"  downloaded {i}/{len(todo)}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} matches failed to download; re-run to retry: {failed}")


def _lineup_path(match_id: int) -> Path:
    return LINEUPS_DIR / f"{match_id}.parquet"


def _download_lineup(match_id: int, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            teams = sb.lineups(match_id=match_id)
            df = pd.concat([t.assign(team=name) for name, t in teams.items()], ignore_index=True)
            df = df[["player_id", "player_name", "player_nickname", "country", "team"]].assign(match_id=match_id)
            df.to_parquet(_lineup_path(match_id), index=False)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def cache_lineups(match_ids, workers: int = 8) -> None:
    """Download every match lineup not already cached (one call per match)."""
    LINEUPS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [m for m in match_ids if not _lineup_path(m).exists()]
    print(f"{len(match_ids) - len(todo)} lineups cached, {len(todo)} to download")
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_lineup, m): m for m in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:
                failed.append(futures[fut])
                print(f"  lineup {futures[fut]} failed: {exc}")
            if i % 250 == 0 or i == len(todo):
                print(f"  downloaded {i}/{len(todo)}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} lineups failed to download; re-run to retry: {failed}")


def build_player_names(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per player: full name, common name, and the name to show in tables and charts."""
    lineups = pd.concat([pd.read_parquet(_lineup_path(m)) for m in matches.match_id], ignore_index=True)
    names = lineups.drop_duplicates("player_id")[["player_id", "player_name", "player_nickname", "country"]].copy()
    names["display_name"] = names["player_nickname"].fillna(names["player_name"])
    names["player_id"] = names["player_id"].astype(int)
    return names.reset_index(drop=True)


def read_events(match_id: int) -> pd.DataFrame:
    return _from_cache(pd.read_parquet(_event_path(match_id)))


# ---------------------------------------------------------------------------
# Shots
# ---------------------------------------------------------------------------

def _match_shots(events: pd.DataFrame) -> pd.DataFrame:
    shots = events[events["type"] == "Shot"].copy()
    if shots.empty:
        return shots

    for col in SHOT_FLAGS:
        shots[col] = shots[col].fillna(False).astype(bool) if col in shots else False

    shots["x"] = shots["location"].str[0]
    shots["y"] = shots["location"].str[1]
    shots["shot_freeze_frame"] = [json.dumps(ff) if ff else None for ff in shots["shot_freeze_frame"]]

    # Join each shot to its key pass (if any) for the passer and assist type
    passes = events[events["type"] == "Pass"].set_index("id")
    kp_cols = [c for c in KEY_PASS_FIELDS if c in passes]
    kp = passes[kp_cols].add_prefix("key_pass_")
    shots = shots.join(kp, on="shot_key_pass_id")
    for c in KEY_PASS_FIELDS:
        if f"key_pass_{c}" not in shots:
            shots[f"key_pass_{c}"] = None

    keep = [
        "id", "match_id", "period", "minute", "second", "team", "player", "player_id",
        "x", "y", "shot_outcome", "shot_body_part", "shot_type", "shot_technique", "play_pattern",
        *SHOT_FLAGS, "shot_key_pass_id", *[f"key_pass_{c}" for c in KEY_PASS_FIELDS],
        "shot_freeze_frame", "shot_statsbomb_xg",
    ]
    return shots[keep]


def build_shots(matches: pd.DataFrame) -> pd.DataFrame:
    shots = pd.concat([_match_shots(read_events(m)) for m in matches.match_id], ignore_index=True)
    shots["is_goal"] = (shots["shot_outcome"] == "Goal").astype(int)
    for c in ["key_pass_pass_cross", "key_pass_pass_cut_back", "key_pass_pass_through_ball"]:
        shots[c] = shots[c].fillna(False).astype(bool)
    meta = matches[["match_id", "competition", "season", "match_week", "match_date"]]
    return shots.merge(meta, on="match_id", how="left")


# ---------------------------------------------------------------------------
# Minutes played
# ---------------------------------------------------------------------------

def _match_minutes(events: pd.DataFrame) -> pd.DataFrame:
    """Minutes per player from Starting XI, Substitution and red-card events.

    Times use StatsBomb's running match clock (minute + second / 60). A player who
    starts plays from 0, a substitute from the minute he comes on, and everyone plays
    until he is subbed off, sent off, or the last event of the match.
    """
    t = events["minute"] + events["second"] / 60
    match_end = t.max()
    on, off, team_of, name_of, started = {}, {}, {}, {}, {}

    for _, row in events[events["type"] == "Starting XI"].iterrows():
        for p in row["tactics"]["lineup"]:
            pid = p["player"]["id"]
            on[pid], team_of[pid], name_of[pid], started[pid] = 0.0, row["team"], p["player"]["name"], True

    for i, row in events[events["type"] == "Substitution"].iterrows():
        off[row["player_id"]] = t[i]
        pid = int(row["substitution_replacement_id"])
        on[pid], team_of[pid], name_of[pid], started[pid] = t[i], row["team"], row["substitution_replacement"], False

    card_cols = [c for c in ["foul_committed_card", "bad_behaviour_card"] if c in events]
    for col in card_cols:
        for i, row in events[events[col].isin(RED_CARDS)].iterrows():
            off[row["player_id"]] = min(off.get(row["player_id"], match_end), t[i])

    return pd.DataFrame({
        "match_id": events["match_id"].iloc[0],
        "player_id": list(on),
        "player": [name_of[p] for p in on],
        "team": [team_of[p] for p in on],
        "started": [started[p] for p in on],
        "minutes": [max(off.get(p, match_end) - on[p], 0.0) for p in on],
    })


def build_minutes(matches: pd.DataFrame) -> pd.DataFrame:
    minutes = pd.concat([_match_minutes(read_events(m)) for m in matches.match_id], ignore_index=True)
    meta = matches[["match_id", "competition", "season", "match_week"]]
    return minutes.merge(meta, on="match_id", how="left")


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def position_group(position: str) -> str:
    """Collapse StatsBomb's 24 positions into GK / DEF / MID / FWD."""
    if position == "Goalkeeper":
        return "GK"
    if "Back" in position:
        return "DEF"
    if "Forward" in position or "Wing" in position or "Striker" in position:
        return "FWD"
    return "MID"


def build_positions(matches: pd.DataFrame) -> pd.DataFrame:
    """Each player's most common position across all his on-ball events."""
    counts = []
    for m in matches.match_id:
        e = pd.read_parquet(_event_path(m), columns=["player_id", "player", "position"]).dropna()
        counts.append(e.groupby(["player_id", "player", "position"]).size().rename("n").reset_index())
    counts = pd.concat(counts).groupby(["player_id", "player", "position"], as_index=False)["n"].sum()
    top = counts.sort_values("n", ascending=False).drop_duplicates("player_id")
    top["position_group"] = top["position"].map(position_group)
    top["player_id"] = top["player_id"].astype(int)
    return top[["player_id", "player", "position", "position_group"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public helpers used by the notebooks
# ---------------------------------------------------------------------------

def load_shots() -> pd.DataFrame:
    if not SHOTS_PATH.exists():
        build_all()
    return pd.read_parquet(SHOTS_PATH)


def load_minutes() -> pd.DataFrame:
    if not MINUTES_PATH.exists():
        build_all()
    return pd.read_parquet(MINUTES_PATH)


def load_positions() -> pd.DataFrame:
    if not POSITIONS_PATH.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        build_positions(load_matches()).to_parquet(POSITIONS_PATH, index=False)
    return pd.read_parquet(POSITIONS_PATH)


def load_player_names() -> pd.DataFrame:
    if not PLAYER_NAMES_PATH.exists():
        matches = load_matches()
        cache_lineups(matches.match_id.tolist())
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        build_player_names(matches).to_parquet(PLAYER_NAMES_PATH, index=False)
    return pd.read_parquet(PLAYER_NAMES_PATH)


def build_all() -> None:
    matches = load_matches()
    cache_events(matches.match_id.tolist())
    cache_lineups(matches.match_id.tolist())

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    shots = build_shots(matches)
    shots.to_parquet(SHOTS_PATH, index=False)
    minutes = build_minutes(matches)
    minutes.to_parquet(MINUTES_PATH, index=False)
    build_positions(matches).to_parquet(POSITIONS_PATH, index=False)
    build_player_names(matches).to_parquet(PLAYER_NAMES_PATH, index=False)

    print("\nMatches and shots by league")
    summary = pd.DataFrame({
        "matches": matches.groupby("competition").size(),
        "shots": shots.groupby("competition").size(),
        "penalties": shots[shots.shot_type == "Penalty"].groupby("competition").size(),
        "goals": shots.groupby("competition")["is_goal"].sum(),
    })
    summary.loc["Total"] = summary.sum()
    print(summary.to_string())


if __name__ == "__main__":
    build_all()

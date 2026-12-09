"""Player metrics built on the xG model, and the split-half repeatability test.

Every shot's xG is an out-of-fold prediction: the shot is scored by a model
trained on other matches only, so no player's numbers are flattered by the
model having seen his own shots during training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import features as F
from src import models as M

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Minimum sample for the player rankings: roughly ten full matches
MIN_MINUTES = 900


def load_final_model_config() -> dict:
    """Tuned LightGBM settings and flat penalty xG saved by notebook 02."""
    return json.loads((RESULTS_DIR / "final_model.json").read_text())


# ---------------------------------------------------------------------------
# xG for every shot
# ---------------------------------------------------------------------------

def out_of_fold_xg(shots: pd.DataFrame, lgbm_params: dict, penalty_xg: float,
                   n_splits: int = M.N_FOLDS) -> pd.Series:
    """xG for every shot, penalties included.

    Non-penalty shots: 5-fold GroupKFold over matches. Each fold's model is trained
    on the other 80% of matches and predicts the held-out 20%, so every shot gets a
    prediction from a model that never saw its match. Penalties get the flat rate.
    """
    op = F.open_play_shots(shots)
    X = F.build_features(op)
    y = op["is_goal"].to_numpy()

    xg = pd.Series(np.nan, index=shots.index, name="xg")
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, op["match_id"]):
        model = M.fit_lgbm(X.iloc[tr], y[tr], lgbm_params)
        xg.loc[op.index[te]] = M.predict_lgbm(model, X.iloc[te])
    xg.loc[shots["shot_type"] == "Penalty"] = penalty_xg
    return xg


# ---------------------------------------------------------------------------
# Player table
# ---------------------------------------------------------------------------

def _main_value(df: pd.DataFrame, key: str, value: str, weight: str) -> pd.Series:
    """For each `key`, the `value` with the most total `weight` (e.g. a player's main team by minutes)."""
    w = df.groupby([key, value])[weight].sum().reset_index()
    return w.sort_values(weight, ascending=False).drop_duplicates(key).set_index(key)[value]


def player_metrics(shots: pd.DataFrame, minutes: pd.DataFrame, positions: pd.DataFrame | None = None,
                   names: pd.DataFrame | None = None) -> pd.DataFrame:
    """Season totals and per-90 numbers for every player who played.

    `shots` must have an `xg` column (see out_of_fold_xg). All finishing and
    chance numbers are non-penalty. xA is the xG of the non-penalty shots that
    came straight from the player's key passes. If `names` is given, `player` is
    the common name (e.g. "Cristiano Ronaldo") and `full_name` the full one.
    """
    np_shots = shots[shots["shot_type"] != "Penalty"]
    pens = shots[shots["shot_type"] == "Penalty"]

    mins = minutes.groupby("player_id").agg(minutes=("minutes", "sum"), matches=("match_id", "nunique"),
                                            starts=("started", "sum"))
    event_names = minutes.drop_duplicates("player_id").set_index("player_id")["player"]
    team = _main_value(minutes, "player_id", "team", "minutes")
    league = _main_value(minutes, "player_id", "competition", "minutes")

    shooting = np_shots.groupby("player_id").agg(np_shots=("is_goal", "size"), np_goals=("is_goal", "sum"),
                                                 npxg=("xg", "sum"), sb_npxg=("shot_statsbomb_xg", "sum"))
    creating = np_shots.dropna(subset=["key_pass_player_id"]).groupby("key_pass_player_id").agg(
        key_passes=("xg", "size"), xa=("xg", "sum"), assists=("is_goal", "sum"))
    creating.index = creating.index.astype(int)
    penalties = pens.groupby("player_id").agg(pens_taken=("is_goal", "size"), pens_scored=("is_goal", "sum"))

    t = mins.join(event_names).join(team).join(league).join(shooting).join(creating).join(penalties)
    count_cols = ["np_shots", "np_goals", "npxg", "sb_npxg", "key_passes", "xa", "assists", "pens_taken", "pens_scored"]
    t[count_cols] = t[count_cols].fillna(0)
    t = t.rename(columns={"competition": "league"})

    if names is not None:
        n = names.set_index("player_id")
        t["full_name"] = t["player"]
        t["player"] = n["display_name"].reindex(t.index).fillna(t["player"])
        t["country"] = n["country"].reindex(t.index)

    if positions is not None:
        pos = positions.set_index("player_id")[["position", "position_group"]]
        t = t.join(pos)
        t[["position", "position_group"]] = t[["position", "position_group"]].fillna("Unknown")

    t["xg_per_shot"] = t["npxg"] / t["np_shots"].replace(0, np.nan)
    t["goals_minus_xg"] = t["np_goals"] - t["npxg"]
    t["npxg_plus_xa"] = t["npxg"] + t["xa"]

    per90 = t["minutes"] / 90
    for col in ["np_goals", "npxg", "np_shots", "xa", "key_passes", "goals_minus_xg", "npxg_plus_xa"]:
        t[f"{col}_p90"] = t[col] / per90

    t.index = t.index.astype(int)
    t.index.name = "player_id"
    front = ["player", "team", "league", "position", "position_group", "country", "minutes", "matches", "starts"]
    front = [c for c in front if c in t.columns]
    return t[front + [c for c in t.columns if c not in front]]


def qualified(players: pd.DataFrame, min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """Players over the minimum-minutes threshold, so one hot month can't top the rankings."""
    return players[players["minutes"] >= min_minutes]


# ---------------------------------------------------------------------------
# Repeatability: is a metric skill or noise?
# ---------------------------------------------------------------------------

# Each player needs this many minutes in BOTH halves of the season to be compared
MIN_MINUTES_PER_HALF = 450

SPLIT_HALF_METRICS = {
    "goals_minus_xg_p90": "Goals minus xG per 90 (finishing)",
    "goals_minus_xg_per_shot": "Goals minus xG per shot (finishing)",
    "npxg_p90": "npxG per 90 (chance volume)",
    "xa_p90": "xA per 90 (chance creation)",
    "np_shots_p90": "Shots per 90",
    "xg_per_shot": "xG per shot (shot quality)",
    "np_goals_p90": "Goals per 90",
}


def split_half_table(shots: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    """Player metrics computed separately for odd and even match weeks.

    Returns one row per player with columns like `npxg_p90_odd` and `npxg_p90_even`.
    Odd/even weeks interleave through the season, so both halves see similar
    opponents, form and weather instead of "autumn vs spring".
    """
    shots = shots.assign(half=np.where(shots["match_week"] % 2 == 1, "odd", "even"))
    minutes = minutes.assign(half=np.where(minutes["match_week"] % 2 == 1, "odd", "even"))
    np_shots = shots[shots["shot_type"] != "Penalty"]

    mins = minutes.groupby(["player_id", "half"])["minutes"].sum()
    shooting = np_shots.groupby(["player_id", "half"]).agg(np_shots=("is_goal", "size"),
                                                          np_goals=("is_goal", "sum"), npxg=("xg", "sum"))
    creating = (np_shots.dropna(subset=["key_pass_player_id"])
                .assign(player_id=lambda d: d["key_pass_player_id"].astype(int))
                .groupby(["player_id", "half"])["xg"].sum().rename("xa"))

    t = pd.concat([mins, shooting, creating], axis=1)
    t[["np_shots", "np_goals", "npxg", "xa"]] = t[["np_shots", "np_goals", "npxg", "xa"]].fillna(0)
    t = t[t["minutes"].notna()]

    per90 = t["minutes"] / 90
    t["npxg_p90"] = t["npxg"] / per90
    t["xa_p90"] = t["xa"] / per90
    t["np_shots_p90"] = t["np_shots"] / per90
    t["np_goals_p90"] = t["np_goals"] / per90
    t["goals_minus_xg_p90"] = (t["np_goals"] - t["npxg"]) / per90
    t["goals_minus_xg_per_shot"] = (t["np_goals"] - t["npxg"]) / t["np_shots"].replace(0, np.nan)
    t["xg_per_shot"] = t["npxg"] / t["np_shots"].replace(0, np.nan)

    wide = t.unstack("half")
    wide.columns = [f"{metric}_{half}" for metric, half in wide.columns]
    return wide


def split_half_correlations(halves: pd.DataFrame, metrics: dict = SPLIT_HALF_METRICS) -> pd.DataFrame:
    """Pearson r between odd- and even-week values, with a 95% interval (Fisher z).

    Also reports the Spearman-Brown estimate of full-season reliability,
    2r / (1 + r): how well a whole season's value would track the player's true level.
    """
    rows = []
    for col, label in metrics.items():
        pair = halves[[f"{col}_odd", f"{col}_even"]].dropna()
        n = len(pair)
        r = pair.corr().iloc[0, 1]
        z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
        lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
        rows.append({"metric": label, "column": col, "players": n, "r": r, "ci_low": lo, "ci_high": hi,
                     "full_season_reliability": 2 * r / (1 + r) if r > 0 else np.nan})
    return pd.DataFrame(rows).set_index("metric")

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

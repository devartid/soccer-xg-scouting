"""Shot features for the xG model.

StatsBomb's pitch is 120 x 80. The goal is centred at (120, 40) with posts at
y = 36 and y = 44, so the goal mouth is 8 units wide.

Main entry points:
    open_play_shots(shots)  drop penalties (they get a flat xG instead)
    build_features(shots)   one numeric row per shot, columns = ALL_FEATURES
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

GOAL_X, GOAL_Y = 120.0, 40.0
POST_HALF_WIDTH = 4.0  # posts at GOAL_Y +/- 4
LEFT_POST = (GOAL_X, GOAL_Y - POST_HALF_WIDTH)
RIGHT_POST = (GOAL_X, GOAL_Y + POST_HALF_WIDTH)

# Nearest-defender distance is capped here; beyond ~10 yards extra space adds little,
# and it gives a sensible value when no defender is in the freeze frame.
NEAREST_DEFENDER_CAP = 10.0

TARGET = "is_goal"

# Never allowed as model inputs: the outcome itself and StatsBomb's own xG (benchmark only)
FORBIDDEN_FEATURES = {"is_goal", "shot_outcome", "shot_statsbomb_xg"}

BASELINE_FEATURES = ["distance", "angle"]

CONTEXT_FEATURES = [
    # body part (reference: foot)
    "body_head", "body_other",
    # shot type (reference: open play). Free kicks and the 7 shots direct from a corner
    # are combined: 7 shots are too few to estimate a separate effect.
    "direct_set_piece",
    # play pattern (reference: regular play, which also absorbs the rare "Other")
    "pattern_counter", "pattern_corner", "pattern_free_kick", "pattern_throw_in",
    "pattern_goal_kick", "pattern_keeper", "pattern_kick_off",
    # shot flags
    "first_time", "under_pressure", "one_on_one", "open_goal", "follows_dribble", "aerial_won",
    # assist type from the key pass (reference: none, i.e. no key pass)
    "assist_pass", "assist_cross", "assist_through_ball", "assist_cut_back", "assist_set_piece",
]

FREEZE_FRAME_FEATURES = [
    "defenders_in_triangle",   # opposing outfield players inside the ball-post-post triangle
    "nearest_defender_dist",   # distance to the closest opposing outfield player (capped)
    "gk_dist_from_line",       # how far the keeper is off his goal line
    "gk_missing",              # 1 if the keeper isn't in the freeze frame
]

ALL_FEATURES = BASELINE_FEATURES + CONTEXT_FEATURES + FREEZE_FRAME_FEATURES

PLAY_PATTERNS = {
    "From Counter": "pattern_counter",
    "From Corner": "pattern_corner",
    "From Free Kick": "pattern_free_kick",
    "From Throw In": "pattern_throw_in",
    "From Goal Kick": "pattern_goal_kick",
    "From Keeper": "pattern_keeper",
    "From Kick Off": "pattern_kick_off",
}

SHOT_FLAGS = {
    "shot_first_time": "first_time",
    "under_pressure": "under_pressure",
    "shot_one_on_one": "one_on_one",
    "shot_open_goal": "open_goal",
    "shot_follows_dribble": "follows_dribble",
    "shot_aerial_won": "aerial_won",
}

ASSIST_TYPES = ["none", "pass", "cross", "through_ball", "cut_back", "set_piece"]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def shot_distance(x, y):
    """Straight-line distance from the shot to the centre of the goal."""
    return np.hypot(GOAL_X - np.asarray(x, float), GOAL_Y - np.asarray(y, float))


def shot_angle(x, y):
    """Angle (radians, 0 to pi) between the lines from the shot to each post.

    Spec formula: theta = arctan(8 (120 - x) / ((120 - x)^2 + (y - 40)^2 - 16)),
    adding pi when the denominator is negative. arctan2(numerator, denominator)
    does exactly that in one step, because the numerator is never negative.
    """
    # A few shots are logged just past the goal line (x > 120); treat them as on the line
    dx = np.clip(GOAL_X - np.asarray(x, float), 0, None)
    dy = np.asarray(y, float) - GOAL_Y
    numerator = 2 * POST_HALF_WIDTH * dx                 # 8 (120 - x)
    denominator = dx**2 + dy**2 - POST_HALF_WIDTH**2     # (120 - x)^2 + (y - 40)^2 - 16
    return np.arctan2(numerator, denominator)


def in_triangle(points, a, b, c) -> np.ndarray:
    """True for each point inside (or on the edge of) triangle abc.

    Uses the sign of the cross product along each edge: a point is inside when it
    sits on the same side of all three edges.
    """
    p = np.asarray(points, float).reshape(-1, 2)

    def side(p1, p2):
        return (p[:, 0] - p2[0]) * (p1[1] - p2[1]) - (p1[0] - p2[0]) * (p[:, 1] - p2[1])

    d1, d2, d3 = side(a, b), side(b, c), side(c, a)
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_neg & has_pos)


# ---------------------------------------------------------------------------
# Freeze frame
# ---------------------------------------------------------------------------

def freeze_frame_features(x: float, y: float, frame) -> dict:
    """Defender and goalkeeper features from one shot's freeze frame.

    `frame` is the StatsBomb list of players (or its JSON text). Only opponents
    matter here: outfield opponents are "defenders", plus the opposing keeper.
    """
    if isinstance(frame, str):
        frame = json.loads(frame)
    frame = frame or []

    opponents = [p for p in frame if not p["teammate"]]
    keepers = [p for p in opponents if p["position"]["name"] == "Goalkeeper"]
    defenders = np.array([p["location"] for p in opponents
                          if p["position"]["name"] != "Goalkeeper"], float).reshape(-1, 2)

    if len(defenders):
        inside = in_triangle(defenders, (x, y), LEFT_POST, RIGHT_POST).sum()
        nearest = np.hypot(defenders[:, 0] - x, defenders[:, 1] - y).min()
    else:
        inside, nearest = 0, NEAREST_DEFENDER_CAP

    if keepers:
        gk_dist, gk_missing = max(GOAL_X - keepers[0]["location"][0], 0.0), 0
    else:
        gk_dist, gk_missing = 0.0, 1  # assume he's on his line; the flag lets the model adjust

    return {
        "defenders_in_triangle": int(inside),
        "nearest_defender_dist": float(min(nearest, NEAREST_DEFENDER_CAP)),
        "gk_dist_from_line": float(gk_dist),
        "gk_missing": gk_missing,
    }


# ---------------------------------------------------------------------------
# Assist type
# ---------------------------------------------------------------------------

def assist_type(shots: pd.DataFrame) -> pd.Series:
    """Classify each shot's key pass.

    Order of precedence when a pass fits several labels: a corner or free-kick
    delivery is a set piece even if it is also a cross; then cut-back, through ball,
    cross; any other key pass is "pass". Shots with no key pass are "none".
    """
    has_kp = shots["shot_key_pass_id"].notna()
    set_piece = shots["key_pass_pass_type"].isin(["Corner", "Free Kick"])
    cut_back = shots["key_pass_pass_cut_back"].fillna(False).astype(bool)
    through = (shots["key_pass_pass_through_ball"].fillna(False).astype(bool)
               | (shots["key_pass_pass_technique"] == "Through Ball"))
    cross = shots["key_pass_pass_cross"].fillna(False).astype(bool)

    label = np.select(
        [~has_kp, set_piece, cut_back, through, cross],
        ["none", "set_piece", "cut_back", "through_ball", "cross"],
        default="pass",
    )
    return pd.Series(label, index=shots.index, name="assist_type")


# ---------------------------------------------------------------------------
# Feature table
# ---------------------------------------------------------------------------

def open_play_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """All non-penalty shots: the data the xG model is trained and tested on."""
    return shots[shots["shot_type"] != "Penalty"].copy()


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """One numeric row per shot with exactly the columns in ALL_FEATURES.

    Same index as `shots`, so it lines up with the target and with match_id.
    Pass non-penalty shots only (see open_play_shots).
    """
    if (shots["shot_type"] == "Penalty").any():
        raise ValueError("Penalties must be removed before building model features")

    f = pd.DataFrame(index=shots.index)
    f["distance"] = shot_distance(shots["x"], shots["y"])
    f["angle"] = shot_angle(shots["x"], shots["y"])

    body = shots["shot_body_part"]
    f["body_head"] = (body == "Head").astype(int)
    f["body_other"] = (body == "Other").astype(int)

    f["direct_set_piece"] = shots["shot_type"].isin(["Free Kick", "Corner"]).astype(int)

    for pattern, col in PLAY_PATTERNS.items():
        f[col] = (shots["play_pattern"] == pattern).astype(int)

    for raw, col in SHOT_FLAGS.items():
        f[col] = shots[raw].fillna(False).astype(int)

    assist = assist_type(shots)
    for a in ASSIST_TYPES[1:]:  # "none" is the reference category
        f[f"assist_{a}"] = (assist == a).astype(int)

    ff = [freeze_frame_features(x, y, frame)
          for x, y, frame in zip(shots["x"], shots["y"], shots["shot_freeze_frame"])]
    ff = pd.DataFrame(ff, index=shots.index)
    for col in FREEZE_FRAME_FEATURES:
        f[col] = ff[col]

    return f[ALL_FEATURES]

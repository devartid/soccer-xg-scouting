"""Checks that catch the mistakes that would quietly ruin an xG model.

Most tests use small hand-made shots, so they run without downloading anything.
Tests marked `needs_data` also run on the real cached shots and are skipped if
`python -m src.load_data` hasn't been run yet.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src.load_data import SHOTS_PATH
from src.models import split_by_match

needs_data = pytest.mark.skipif(not SHOTS_PATH.exists(), reason="run `python -m src.load_data` first")


def make_shot(**overrides) -> dict:
    """One plain open-play shot from the penalty spot; override any field."""
    shot = {
        "id": "s1", "match_id": 1, "x": 108.0, "y": 40.0,
        "shot_type": "Open Play", "shot_body_part": "Right Foot", "play_pattern": "Regular Play",
        "shot_outcome": "Saved", "is_goal": 0, "shot_statsbomb_xg": 0.3,
        "shot_first_time": False, "under_pressure": False, "shot_one_on_one": False,
        "shot_open_goal": False, "shot_follows_dribble": False, "shot_aerial_won": False,
        "shot_key_pass_id": None, "key_pass_pass_type": None, "key_pass_pass_technique": None,
        "key_pass_pass_cross": False, "key_pass_pass_cut_back": False,
        "key_pass_pass_through_ball": False, "shot_freeze_frame": None,
    }
    shot.update(overrides)
    return shot


def player(x, y, teammate=False, position="Center Back"):
    return {"location": [x, y], "teammate": teammate,
            "position": {"name": position}, "player": {"id": 0, "name": ""}}


@pytest.fixture(scope="module")
def real_shots():
    return pd.read_parquet(SHOTS_PATH)


# ---------------------------------------------------------------------------
# Distance and angle
# ---------------------------------------------------------------------------

def test_distance_known_points():
    assert F.shot_distance(108, 40) == pytest.approx(12.0)   # penalty spot, straight on
    assert F.shot_distance(120, 40) == pytest.approx(0.0)    # goal centre
    assert F.shot_distance(117, 44) == pytest.approx(5.0)    # 3-4-5 triangle


def test_angle_known_points():
    # From (108, 40) each post is 4 wide and 12 deep: angle = 2 * atan(4 / 12)
    assert F.shot_angle(108, 40) == pytest.approx(2 * np.arctan(4 / 12))
    assert np.degrees(F.shot_angle(108, 40)) == pytest.approx(36.87, abs=0.01)
    # On the goal line between the posts, the whole goal is open: 180 degrees
    assert F.shot_angle(120, 40) == pytest.approx(np.pi)
    # On the goal line outside the posts there is no angle at all
    assert F.shot_angle(120, 30) == pytest.approx(0.0)


def test_angle_matches_spec_formula_including_close_shots():
    # Spec: arctan(8 (120 - x) / ((120 - x)^2 + (y - 40)^2 - 16)), plus pi if denominator < 0
    for x, y in [(108, 40), (100, 25), (118.5, 40), (119, 38), (90, 70)]:
        num = 8 * (120 - x)
        den = (120 - x) ** 2 + (y - 40) ** 2 - 16
        expected = np.arctan(num / den) + (np.pi if den < 0 else 0)
        assert F.shot_angle(x, y) == pytest.approx(expected)


def test_angle_symmetric_and_shrinks_with_distance():
    assert F.shot_angle(105, 33) == pytest.approx(F.shot_angle(105, 47))
    assert F.shot_angle(100, 40) < F.shot_angle(110, 40)


def test_angle_stays_in_range_past_goal_line():
    assert 0 <= F.shot_angle(120.5, 41) <= np.pi


# ---------------------------------------------------------------------------
# Freeze frame and assist type
# ---------------------------------------------------------------------------

def test_freeze_frame_features():
    frame = [
        player(112, 40),                            # defender in the shooting triangle
        player(110, 20),                            # defender outside it
        player(111, 40, teammate=True),             # teammate in the triangle: ignored
        player(118, 40, position="Goalkeeper"),     # keeper 2 yards off his line
    ]
    out = F.freeze_frame_features(108, 40, json.dumps(frame))
    assert out["defenders_in_triangle"] == 1
    assert out["nearest_defender_dist"] == pytest.approx(4.0)
    assert out["gk_dist_from_line"] == pytest.approx(2.0)
    assert out["gk_missing"] == 0


def test_freeze_frame_missing_keeper_and_defenders():
    out = F.freeze_frame_features(108, 40, [player(100, 40, teammate=True)])
    assert out["defenders_in_triangle"] == 0
    assert out["nearest_defender_dist"] == F.NEAREST_DEFENDER_CAP
    assert out["gk_missing"] == 1


def test_assist_types():
    shots = pd.DataFrame([
        make_shot(),                                                           # no key pass
        make_shot(shot_key_pass_id="k"),                                       # ordinary pass
        make_shot(shot_key_pass_id="k", key_pass_pass_cross=True),
        make_shot(shot_key_pass_id="k", key_pass_pass_through_ball=True),
        make_shot(shot_key_pass_id="k", key_pass_pass_cut_back=True),
        make_shot(shot_key_pass_id="k", key_pass_pass_type="Corner", key_pass_pass_cross=True),
    ])
    assert F.assist_type(shots).tolist() == ["none", "pass", "cross", "through_ball", "cut_back", "set_piece"]


# ---------------------------------------------------------------------------
# Leakage and data hygiene
# ---------------------------------------------------------------------------

def test_target_and_statsbomb_xg_never_features():
    assert not F.FORBIDDEN_FEATURES & set(F.ALL_FEATURES)
    X = F.build_features(pd.DataFrame([make_shot()]))
    assert not F.FORBIDDEN_FEATURES & set(X.columns)
    assert list(X.columns) == F.ALL_FEATURES


def test_build_features_refuses_penalties():
    shots = pd.DataFrame([make_shot(), make_shot(shot_type="Penalty")])
    with pytest.raises(ValueError):
        F.build_features(shots)


def test_open_play_shots_drops_penalties():
    shots = pd.DataFrame([make_shot(), make_shot(shot_type="Penalty"), make_shot(shot_type="Free Kick")])
    kept = F.open_play_shots(shots)
    assert len(kept) == 2
    assert (kept.shot_type != "Penalty").all()


def test_split_has_no_match_on_both_sides():
    shots = pd.DataFrame({"match_id": np.repeat(np.arange(50), 20)})
    train, test = split_by_match(shots)
    assert set(shots.loc[train, "match_id"]).isdisjoint(shots.loc[test, "match_id"])
    assert len(train) + len(test) == len(shots)


@needs_data
def test_real_data_no_penalties_in_training_set(real_shots):
    op = F.open_play_shots(real_shots)
    train, _ = split_by_match(op)
    assert (op.loc[train, "shot_type"] != "Penalty").all()
    assert len(op) == len(real_shots) - (real_shots.shot_type == "Penalty").sum()


@needs_data
def test_real_data_no_match_in_train_and_test(real_shots):
    op = F.open_play_shots(real_shots)
    train, test = split_by_match(op)
    assert set(op.loc[train, "match_id"]).isdisjoint(op.loc[test, "match_id"])
    test_share = op.loc[test, "match_id"].nunique() / op.match_id.nunique()
    assert test_share == pytest.approx(0.2, abs=0.01)


@needs_data
def test_real_data_features_are_complete(real_shots):
    X = F.build_features(F.open_play_shots(real_shots))
    assert list(X.columns) == F.ALL_FEATURES
    assert not X.isna().any().any()
    assert X["angle"].between(0, np.pi).all()

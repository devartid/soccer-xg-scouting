"""Training and evaluation helpers for the xG models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE = 42
TEST_SIZE = 0.2


def split_by_match(shots: pd.DataFrame, test_size: float = TEST_SIZE,
                   random_state: int = RANDOM_STATE) -> tuple[pd.Index, pd.Index]:
    """Hold out a share of matches (not shots) as the test set.

    Every shot from a given match lands on the same side, so the model is never
    tested on a game it has already seen part of. Returns (train_index, test_index).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_pos, test_pos = next(splitter.split(shots, groups=shots["match_id"]))
    return shots.index[train_pos], shots.index[test_pos]

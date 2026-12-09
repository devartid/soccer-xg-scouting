"""Shot features for the xG model.

StatsBomb's pitch is 120 x 80. The goal is centred at (120, 40) with posts at
y = 36 and y = 44, so the goal mouth is 8 units wide.
"""

from __future__ import annotations

import numpy as np

GOAL_X, GOAL_Y = 120.0, 40.0
POST_HALF_WIDTH = 4.0  # posts at GOAL_Y +/- 4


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

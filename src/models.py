"""Training and evaluation helpers for the xG models."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def split_by_match(shots: pd.DataFrame, test_size: float = TEST_SIZE,
                   random_state: int = RANDOM_STATE) -> tuple[pd.Index, pd.Index]:
    """Hold out a share of matches (not shots) as the test set.

    Every shot from a given match lands on the same side, so the model is never
    tested on a game it has already seen part of. Returns (train_index, test_index).
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_pos, test_pos = next(splitter.split(shots, groups=shots["match_id"]))
    return shots.index[train_pos], shots.index[test_pos]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(y_true, p) -> dict:
    """Log loss (primary), Brier score and ROC AUC, plus predicted vs actual goals."""
    y_true, p = np.asarray(y_true), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": log_loss(y_true, p),
        "brier": brier_score_loss(y_true, p),
        "auc": roc_auc_score(y_true, p),
        "goals": int(y_true.sum()),
        "xg": float(p.sum()),
    }


def calibration_table(y_true, p, bins=(0, .03, .06, .1, .15, .2, .3, .45, .6, .8, 1)) -> pd.DataFrame:
    """Shots grouped by predicted xG: mean prediction against the actual goal rate in each bin."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p, float)})
    df["bin"] = pd.cut(df["p"], bins, include_lowest=True)
    t = df.groupby("bin", observed=True).agg(shots=("y", "size"), mean_xg=("p", "mean"), goal_rate=("y", "mean"))
    # 95% interval for the actual rate (normal approximation), to show which gaps are just noise
    t["ci"] = 1.96 * np.sqrt(t.goal_rate * (1 - t.goal_rate) / t.shots)
    return t


# ---------------------------------------------------------------------------
# Logistic regression (statsmodels, so we get coefficients with standard errors)
# ---------------------------------------------------------------------------

def fit_logit(X: pd.DataFrame, y) -> sm.discrete.discrete_model.BinaryResultsWrapper:
    return sm.Logit(np.asarray(y), sm.add_constant(X, has_constant="add")).fit(disp=False, maxiter=200)


def predict_logit(result, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(result.predict(sm.add_constant(X, has_constant="add")))


def logit_coefficients(result) -> pd.DataFrame:
    """Coefficients as log-odds and odds ratios with 95% intervals, for explaining the model."""
    ci = result.conf_int()
    t = pd.DataFrame({
        "coef": result.params,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "p_value": result.pvalues,
    })
    t["odds_ratio"] = np.exp(t["coef"])
    t["or_low"], t["or_high"] = np.exp(t["ci_low"]), np.exp(t["ci_high"])
    return t


# ---------------------------------------------------------------------------
# Grouped cross-validation on the training matches
# ---------------------------------------------------------------------------

def grouped_cv(fit: Callable, predict: Callable, X: pd.DataFrame, y, groups,
               n_splits: int = N_FOLDS) -> pd.DataFrame:
    """K-fold CV where each fold holds out whole matches. Returns one row of metrics per fold."""
    y = np.asarray(y)
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        model = fit(X.iloc[tr], y[tr])
        rows.append({"fold": fold + 1, **evaluate(y[va], predict(model, X.iloc[va]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Penalties
# ---------------------------------------------------------------------------

def penalty_xg(shots: pd.DataFrame) -> float:
    """Flat penalty xG: the empirical conversion rate of penalties in the given shots."""
    pens = shots[shots["shot_type"] == "Penalty"]
    return float(pens["is_goal"].mean())

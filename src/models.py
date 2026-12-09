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


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

LGBM_BASE = {
    "objective": "binary",
    "learning_rate": 0.03,
    "n_estimators": 2000,       # upper bound; early stopping picks the real number in CV
    "subsample_freq": 1,
    "verbose": -1,
    "random_state": RANDOM_STATE,
}

LGBM_SEARCH_SPACE = {
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [20, 50, 100, 200],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
}


def lgbm_cv(params: dict, X: pd.DataFrame, y, groups, n_splits: int = N_FOLDS) -> dict:
    """Grouped CV for one LightGBM setting. Early stopping on each validation fold
    picks the number of trees; the mean of those becomes n_estimators for the refit."""
    import lightgbm as lgb

    y = np.asarray(y)
    losses, best_iters = [], []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = lgb.LGBMClassifier(**{**LGBM_BASE, **params})
        model.fit(X.iloc[tr], y[tr], eval_X=(X.iloc[va],), eval_y=(y[va],), eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        losses.append(evaluate(y[va], model.predict_proba(X.iloc[va])[:, 1])["log_loss"])
        best_iters.append(model.best_iteration_)
    return {"log_loss": float(np.mean(losses)), "log_loss_sd": float(np.std(losses)),
            "n_estimators": int(np.mean(best_iters))}


def tune_lgbm(X: pd.DataFrame, y, groups, n_iter: int = 40, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Random search over LGBM_SEARCH_SPACE, scored by grouped-CV log loss. Best first."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_iter):
        params = {k: v[rng.integers(len(v))] for k, v in LGBM_SEARCH_SPACE.items()}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        rows.append({**params, **lgbm_cv(params, X, y, groups)})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def fit_lgbm(X: pd.DataFrame, y, params: dict):
    """Refit on all training data with tuned params (n_estimators from CV, no early stopping)."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(**{**LGBM_BASE, **params})
    return model.fit(X, np.asarray(y))


def predict_lgbm(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def bootstrap_log_loss_gap(y_true, p_a, p_b, groups, n_boot: int = 2000,
                           random_state: int = RANDOM_STATE) -> dict:
    """95% interval for log_loss(a) - log_loss(b), resampling whole matches.

    Matches are resampled (not shots) because shots within a game are related.
    A negative gap means model a is better.
    """
    df = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true),
                       "pa": np.clip(np.asarray(p_a, float), 1e-6, 1 - 1e-6),
                       "pb": np.clip(np.asarray(p_b, float), 1e-6, 1 - 1e-6)})
    df["la"] = -(df.y * np.log(df.pa) + (1 - df.y) * np.log(1 - df.pa))
    df["lb"] = -(df.y * np.log(df.pb) + (1 - df.y) * np.log(1 - df.pb))
    per_match = df.groupby("g").agg(la=("la", "sum"), lb=("lb", "sum"), n=("y", "size"))

    rng = np.random.default_rng(random_state)
    idx = rng.integers(0, len(per_match), size=(n_boot, len(per_match)))
    la, lb, n = (per_match[c].to_numpy()[idx].sum(axis=1) for c in ["la", "lb", "n"])
    gaps = (la - lb) / n
    point = (per_match.la.sum() - per_match.lb.sum()) / per_match.n.sum()
    return {"gap": point, "ci_low": np.percentile(gaps, 2.5), "ci_high": np.percentile(gaps, 97.5)}

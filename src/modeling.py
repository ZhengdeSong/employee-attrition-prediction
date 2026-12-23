"""Model pipelines, the capture metric and probability calibration."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FRACS = (0.10, 0.20, 0.30)


def _scaler(num_cols):
    return ColumnTransformer([("sc", StandardScaler(), num_cols)], remainder="passthrough",
                             verbose_feature_names_out=False)


def _l1_logistic(C):
    """L1 logistic regression. Smaller C = stronger penalty (lambda ~ 1/C)."""
    return LogisticRegression(solver="saga", l1_ratio=1.0, class_weight="balanced", C=C,
                              max_iter=5000, random_state=42)


def with_scaler(model, num_cols):
    """Keep the scaler inside the pipeline, so each CV fold fits its own."""
    return Pipeline([("prep", _scaler(num_cols)), ("clf", model)])


def lasso_model(C, num_cols):
    return with_scaler(_l1_logistic(C), num_cols)


def post_lasso_model(C, num_cols):
    """Lasso picks the features, then an unpenalized logistic regression is fit on them."""
    return Pipeline([
        ("prep", _scaler(num_cols)),
        ("select", SelectFromModel(_l1_logistic(C), threshold=1e-8)),
        ("clf", LogisticRegression(C=np.inf, class_weight="balanced", max_iter=5000, random_state=42)),
    ])


def capture_at(y, score, fracs=FRACS):
    """Share of all leavers found in the top x% of employees ranked by score."""
    y_sorted = np.asarray(y)[np.argsort(-score)]
    return [y_sorted[:int(f * len(y_sorted))].sum() / y_sorted.sum() for f in fracs]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt(oof_scores, y):
    """Fit Platt scaling on out-of-fold scores. Returns a function: raw score -> probability."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof_scores), y)
    return lambda s: lr.predict_proba(_logit(s))[:, 1]

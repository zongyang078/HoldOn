"""Track 2 alternative classifier: gradient-boosted trees (scikit-learn ``HistGradientBoostingClassifier``).

Trees split on one feature at a time, so a few decisive columns (e.g. the 3D distance gap) are not diluted
by the many 2D columns, as they can be in the RBF kernel of ``holdon.models.svm``. Missing values (NaN) are
handled natively, so no imputation or scaling is needed. Training rows above ``max_train_rows`` are
subsampled with the class ratio kept, as for the SVM; early stopping is off so a fit is deterministic.
Scores are the decision function (log-odds; 0 = probability 0.5), used by the same decoding as the SVM.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from holdon.models.svm import stratified_subsample


def make_hgb(cfg: Mapping[str, Any], seed: int = 0) -> HistGradientBoostingClassifier:
    """Unfitted classifier from ``configs/track2*.yaml`` -> ``hgb``."""
    return HistGradientBoostingClassifier(
        max_iter=int(cfg.get("max_iter", 300)),
        learning_rate=float(cfg.get("learning_rate", 0.1)),
        max_leaf_nodes=int(cfg.get("max_leaf_nodes", 31)),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 40)),
        l2_regularization=float(cfg.get("l2_regularization", 1.0)),
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )


def fit_hgb(X: np.ndarray, y: np.ndarray, cfg: Mapping[str, Any], seed: int = 0) -> HistGradientBoostingClassifier:
    """Fit on (a stratified subsample of) ``X``, ``y``."""
    y = np.asarray(y, dtype=bool)
    if y.all() or not y.any():
        raise ValueError("Training labels contain a single class")
    rows = stratified_subsample(y, cfg.get("max_train_rows"), np.random.default_rng(seed))
    model = make_hgb(cfg, seed)
    model.fit(np.asarray(X)[rows], y[rows])
    return model

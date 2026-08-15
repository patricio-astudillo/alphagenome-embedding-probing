"""Cross-validation harness for embedding-based tissue classification.

Single source of truth for:
  - Coordinate-blocked CV split assignment (`assign_blocks`)
  - Fold spec generation (`fold_specs`)
  - One-fold train/test evaluation (`evaluate_one_fold`)
  - Cross-chromosome train-on-A/test-on-B evaluation (`evaluate_cross`)

All evaluators support a `shuffle_labels` flag for the negative control:
labels in train are randomly permuted, breaking any X→y association. If
shuffled-AUROC is meaningfully > 0.5, the classifier is exploiting
something other than tissue identity.
"""
from __future__ import annotations

import numpy as np


def assign_blocks(starts: np.ndarray, n_blocks: int) -> np.ndarray:
    """Assign each bin to one of n_blocks contiguous genomic chunks based
    on its start position. Returns int array of block indices."""
    min_s, max_s = starts.min(), starts.max()
    edges = np.linspace(min_s, max_s + 1, n_blocks + 1)
    blocks = np.searchsorted(edges, starts, side="right") - 1
    return np.clip(blocks, 0, n_blocks - 1).astype(np.int32)


def fold_specs(n_blocks: int, cv_test_blocks: int, cv_n_folds: int,
                random_state: int) -> list[tuple[set[int], set[int]]]:
    """Generate (train_blocks, test_blocks) tuples for cv_n_folds folds.
    Each fold picks cv_test_blocks distinct blocks for test."""
    rng = np.random.default_rng(random_state)
    all_blocks = np.arange(n_blocks)
    folds = []
    for _ in range(cv_n_folds):
        test = set(rng.choice(all_blocks, size=cv_test_blocks,
                                replace=False).tolist())
        train = set(all_blocks.tolist()) - test
        folds.append((train, test))
    return folds


def _fit_predict(X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, C: float, class_weight: str,
                  random_state: int) -> tuple[np.ndarray, np.ndarray, object, object]:
    """Standardize, fit logistic regression, predict on test. Returns
    (probability_of_positive, hard_pred, fitted_model, fitted_scaler).
    Lazy import keeps sklearn out of import-time cost for non-classifier scripts."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight=class_weight,
                              random_state=random_state, solver="lbfgs")
    clf.fit(scaler.transform(X_train), y_train)
    score = clf.predict_proba(scaler.transform(X_test))[:, 1]
    pred = (score >= 0.5).astype(int)
    return score, pred, clf, scaler


def _metrics(y_true: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score, accuracy_score
    if len(np.unique(y_true)) < 2:
        return {"auroc": float("nan"), "accuracy": float("nan")}
    return {"auroc": float(roc_auc_score(y_true, score)),
            "accuracy": float(accuracy_score(y_true, pred))}


def evaluate_one_fold(
    X: np.ndarray, y: np.ndarray, blocks: np.ndarray,
    train_blocks: set[int], test_blocks: set[int],
    C: float, class_weight: str, random_state: int,
    shuffle_labels: bool = False,
    keep_model: bool = False,
) -> dict:
    """Train on bins in train_blocks, evaluate on bins in test_blocks.

    `keep_model=True` returns the fitted model + scaler + test_idx + score
    + pred for downstream analysis (e.g. held-out biosample evaluation,
    feature-importance inspection). Otherwise just summary metrics.
    """
    train_mask = np.isin(blocks, list(train_blocks))
    test_mask = np.isin(blocks, list(test_blocks))
    X_tr, X_te = X[train_mask], X[test_mask]
    y_tr = y[train_mask].astype(int)
    y_te = y[test_mask].astype(int)

    if shuffle_labels:
        rng = np.random.default_rng(random_state)
        y_tr = rng.permutation(y_tr)

    base_info = {
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_pos_train": int(y_tr.sum()),
        "n_pos_test": int(y_te.sum()),
    }

    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return {**base_info, "auroc": float("nan"), "accuracy": float("nan")}

    score, pred, clf, scaler = _fit_predict(
        X_tr, y_tr, X_te, C, class_weight, random_state)
    metrics = _metrics(y_te, score, pred)

    out = {**base_info, **metrics}
    if keep_model:
        out["model"] = clf
        out["scaler"] = scaler
        out["test_idx"] = np.where(test_mask)[0]
        out["score"] = score
        out["pred"] = pred
    return out


def evaluate_cross(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    C: float, class_weight: str, random_state: int,
    shuffle_labels: bool = False,
) -> dict:
    """Train on (X_train, y_train), evaluate on (X_test, y_test). Used for
    cross-chromosome and cross-task evaluations where train and test have
    no overlap by construction."""
    if shuffle_labels:
        rng = np.random.default_rng(random_state)
        y_train = rng.permutation(y_train)

    base_info = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_pos_train": int(y_train.sum()),
        "n_pos_test": int(y_test.sum()),
    }

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return {**base_info, "auroc": float("nan"), "accuracy": float("nan")}

    score, pred, _, _ = _fit_predict(
        X_train, y_train, X_test, C, class_weight, random_state)
    return {**base_info, **_metrics(y_test, score, pred)}

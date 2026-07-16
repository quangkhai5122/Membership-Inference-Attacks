from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .types import RidgeFit


def encode_targets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    classes = np.unique(y)
    if classes.size == 2 and set(classes.tolist()).issubset({-1, 1}):
        return y.astype(np.float64), classes
    target = np.zeros((y.size, classes.size), dtype=np.float64)
    target[np.arange(y.size), np.searchsorted(classes, y)] = 1.0
    return target, classes


def fit_ridge(
    design: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    ridge: float,
    *,
    objective_scale: int | None = None,
) -> RidgeFit:
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    design = np.asarray(design, dtype=np.float64)
    train_nodes = np.flatnonzero(np.asarray(train_mask, dtype=bool))
    if train_nodes.size < 2:
        raise ValueError("At least two training nodes are required")
    encoded, _ = encode_targets(y)
    x_train = design[train_nodes]
    target = encoded[train_nodes]
    scale = int(objective_scale or train_nodes.size)
    gram = x_train.T @ x_train + float(ridge) * scale * np.eye(design.shape[1], dtype=np.float64)
    gram_inverse = np.linalg.pinv(gram, hermitian=True)
    coef = gram_inverse @ x_train.T @ target
    return RidgeFit(
        coef=coef,
        gram_inverse=gram_inverse,
        train_design=x_train,
        train_targets=target,
        train_nodes=train_nodes,
        ridge=float(ridge),
        objective_scale=scale,
    )


def predict(fit: RidgeFit, design: np.ndarray, classes: np.ndarray) -> np.ndarray:
    logits = fit.decision_function(design)
    if logits.ndim == 1:
        return np.where(logits >= 0.0, 1, -1)
    return classes[np.argmax(logits, axis=1)]


def per_node_outputs(fit: RidgeFit, design: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    logits = np.asarray(fit.decision_function(design))
    return outputs_from_logits(logits, y)


def outputs_from_logits(logits: np.ndarray, y: np.ndarray, classes: np.ndarray | None = None) -> dict[str, np.ndarray]:
    logits = np.asarray(logits)
    y = np.asarray(y)
    if classes is None:
        classes = np.unique(y)
    else:
        classes = np.asarray(classes)
    if logits.ndim == 1:
        signed_margin = y.astype(np.float64) * logits
        logistic_loss = np.logaddexp(0.0, -signed_margin)
        squared_loss = np.square(y.astype(np.float64) - logits)
        prediction = np.where(logits >= 0.0, 1, -1)
        confidence = 1.0 / (1.0 + np.exp(-np.abs(logits)))
    else:
        class_index = np.searchsorted(classes, y)
        log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
        logistic_loss = -log_probs[np.arange(y.size), class_index]
        encoded = np.zeros_like(logits)
        encoded[np.arange(y.size), class_index] = 1.0
        squared_loss = np.square(encoded - logits).sum(axis=1)
        prediction = classes[np.argmax(logits, axis=1)]
        true_logits = logits[np.arange(y.size), class_index]
        competing_logits = logits.copy()
        competing_logits[np.arange(y.size), class_index] = -np.inf
        # Multiclass log-odds margin.  Unlike a top-two margin, this preserves
        # the exact CE relation: CE = log(1 + exp(-signed_margin)).
        signed_margin = true_logits - logsumexp(competing_logits, axis=1)
        confidence = np.exp(log_probs).max(axis=1)
    return {
        "logits": logits,
        "margin": signed_margin,
        "logistic_loss": logistic_loss,
        "squared_loss": squared_loss,
        "prediction": prediction,
        "confidence": confidence,
        "correct": (prediction == y).astype(np.float64),
    }


def classifier_alignment(fit: RidgeFit, mu: np.ndarray | None) -> float:
    if mu is None or fit.coef.ndim != 1:
        return float("nan")
    denominator = np.linalg.norm(fit.coef) * np.linalg.norm(mu)
    return float(np.dot(fit.coef, mu) / denominator) if denominator > 0 else float("nan")


def leverage(fit: RidgeFit, rows: np.ndarray | None = None) -> np.ndarray:
    x = fit.train_design if rows is None else np.asarray(rows, dtype=np.float64)
    return np.einsum("ij,jk,ik->i", x, fit.gram_inverse, x)


def fixed_design_loo_coefficients(fit: RidgeFit, train_position: int, *, first_order: bool = False) -> np.ndarray:
    x = fit.train_design[train_position]
    target = fit.train_targets[train_position]
    prediction = x @ fit.coef
    residual = prediction - target
    h = float(x @ fit.gram_inverse @ x)
    denominator = 1.0 if first_order else max(1.0 - h, 1e-12)
    update = np.outer(fit.gram_inverse @ x, np.atleast_1d(residual)) / denominator
    result = fit.coef + (update[:, 0] if fit.coef.ndim == 1 else update)
    return result

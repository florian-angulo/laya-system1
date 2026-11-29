# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-hoc LBFGS temperature scaling and calibration metrics (ECE, MCE, NLL, Brier)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def _validate_temperature(temperature: float) -> float:
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and strictly positive, got {temperature!r}")
    return t


def _validate_logits_and_labels(
    logits: np.ndarray,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError(f"logits must have shape (N >= 1, C >= 2), got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must contain only finite values (no NaN or Inf)")
    if labels is None:
        return z, None
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) != z.shape[0]:
        raise ValueError(f"labels must have shape ({z.shape[0]},), got {y.shape}")
    if np.any(y < 0) or np.any(y >= z.shape[1]):
        raise ValueError(f"labels must be in [0, {z.shape[1] - 1}]")
    return z, y


def _log_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = _validate_temperature(temperature)
    z, _ = _validate_logits_and_labels(logits)
    scaled = z / t
    max_val = np.max(scaled, axis=-1, keepdims=True)
    shifted = scaled - max_val
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with positive temperature scaling."""
    return np.exp(_log_softmax(logits, temperature=temperature))


def negative_log_likelihood(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Exact mean cross-entropy via log-softmax (no probability clipping bias)."""
    z, y = _validate_logits_and_labels(logits, labels)
    assert y is not None
    log_probs = _log_softmax(z, temperature=temperature)
    return float(-np.mean(log_probs[np.arange(len(y)), y]))


def brier_score_multiclass(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score: mean squared error against one-hot targets."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] < 2:
        raise ValueError(f"probs must have shape (N >= 1, C >= 2), got {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0 + 1e-9):
        raise ValueError("probs must contain finite values in [0, 1]")
    if y.ndim != 1 or len(y) != p.shape[0] or np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("labels shape or range invalid for probs")
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, float, list[dict[str, float | int]]]:
    """Compute top-label Expected Calibration Error (ECE), MCE, and reliability bins.

    Uses uniform confidence intervals over ``[0, 1]`` following Guo et al. (2017).
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] < 2:
        raise ValueError(f"probs must have shape (N >= 1, C >= 2), got {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0 + 1e-9):
        raise ValueError("probs must contain finite values in [0, 1]")
    if y.ndim != 1 or len(y) != p.shape[0] or np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("labels shape or range invalid for probs")

    p_clipped = np.clip(p, 0.0, 1.0)
    confidences = np.max(p_clipped, axis=-1)
    predictions = np.argmax(p_clipped, axis=-1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_report: list[dict[str, float | int]] = []
    n_total = len(y)

    for idx in range(n_bins):
        lo, hi = float(bin_edges[idx]), float(bin_edges[idx + 1])
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            bins_report.append(
                {
                    "bin_lower": round(lo, 6),
                    "bin_upper": round(hi, 6),
                    "count": 0,
                    "avg_confidence": 0.0,
                    "avg_accuracy": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        bins_report.append(
            {
                "bin_lower": round(lo, 6),
                "bin_upper": round(hi, 6),
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "avg_accuracy": round(avg_acc, 6),
                "gap": round(gap, 6),
            }
        )

    return float(ece), float(mce), bins_report


@dataclass(frozen=True)
class CalibrationMetrics:
    """Summary of probabilistic calibration and classification quality."""

    accuracy: float
    nll: float
    ece: float
    mce: float
    brier: float
    temperature: float
    reliability_bins: list[dict[str, float | int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 6),
            "nll": round(self.nll, 6),
            "ece": round(self.ece, 6),
            "mce": round(self.mce, 6),
            "brier": round(self.brier, 6),
            "temperature": round(self.temperature, 6),
            "reliability_bins": self.reliability_bins,
        }


def compute_calibration_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Evaluate accuracy, NLL, ECE, MCE, and Brier score at a given temperature."""
    t = _validate_temperature(temperature)
    z, y = _validate_logits_and_labels(logits, labels)
    assert y is not None
    probs = softmax(z, temperature=t)
    acc = float(np.mean(np.argmax(probs, axis=-1) == y))
    nll = negative_log_likelihood(z, y, temperature=t)
    ece, mce, bins = expected_calibration_error(probs, y, n_bins=n_bins)
    brier = brier_score_multiclass(probs, y)
    return CalibrationMetrics(
        accuracy=acc,
        nll=nll,
        ece=ece,
        mce=mce,
        brier=brier,
        temperature=t,
        reliability_bins=bins,
    )


class TemperatureScaler:
    """Post-hoc temperature scaling fitted with L-BFGS-B on log-temperature.

    Optimizes exact log-softmax cross-entropy over ``log_t in [-5, 5]`` so the
    objective and analytic gradient remain strictly consistent even on extreme
    logit magnitudes.
    """

    def __init__(self, init_temperature: float = 1.0) -> None:
        self.temperature: float = _validate_temperature(init_temperature)
        self.n_iter_: int = 0
        self.converged_: bool = False

    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        max_iter: int = 200,
    ) -> TemperatureScaler:
        """Fit temperature on a group-disjoint calibration split via L-BFGS-B."""
        z, y = _validate_logits_and_labels(logits, labels)
        assert y is not None
        n = len(y)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            log_t = float(np.clip(params[0], -5.0, 5.0))
            t = float(np.exp(log_t))
            scaled = z / t
            max_val = np.max(scaled, axis=-1, keepdims=True)
            shifted = scaled - max_val
            exp_vals = np.exp(shifted)
            sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
            log_probs = shifted - np.log(sum_exp)
            probs = exp_vals / sum_exp

            loss = float(-np.mean(log_probs[np.arange(n), y]))
            expected_z = np.sum(np.where(probs > 0.0, probs * z, 0.0), axis=-1)
            target_z = z[np.arange(n), y]
            grad_log_t = float(np.mean((target_z - expected_z) / t))
            return loss, np.array([grad_log_t], dtype=np.float64)

        try:
            from scipy.optimize import minimize

            result = minimize(
                loss_and_grad,
                x0=np.array([np.log(self.temperature)], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                bounds=[(-5.0, 5.0)],
                options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-9},
            )
            self.temperature = float(np.exp(result.x[0]))
            self.n_iter_ = int(result.nit)
            self.converged_ = bool(result.success)
        except ModuleNotFoundError:
            import torch

            z_t = torch.tensor(z, dtype=torch.float64)
            y_t = torch.tensor(y, dtype=torch.long)
            log_t_param = torch.nn.Parameter(
                torch.tensor([np.log(self.temperature)], dtype=torch.float64)
            )
            optimizer = torch.optim.LBFGS(
                [log_t_param], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe"
            )
            criterion = torch.nn.CrossEntropyLoss()
            iters = 0

            def closure() -> torch.Tensor:
                nonlocal iters
                iters += 1
                optimizer.zero_grad()
                t_val = torch.exp(log_t_param.clamp(-5.0, 5.0))
                loss = criterion(z_t / t_val, y_t)
                loss.backward()
                return loss

            final_loss = optimizer.step(closure)
            grad_val = (
                float(log_t_param.grad.abs().item()) if log_t_param.grad is not None else float("inf")
            )
            self.temperature = float(torch.exp(log_t_param.detach().clamp(-5.0, 5.0)).item())
            self.n_iter_ = iters
            self.converged_ = bool(
                math.isfinite(float(final_loss.item())) and (grad_val < 1e-4 or iters < max_iter)
            )
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities."""
        return softmax(logits, temperature=self.temperature)

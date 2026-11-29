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


def _validate_binary_logits_and_labels(
    logits: np.ndarray,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or z.shape[0] == 0:
        raise ValueError(f"binary logits must have shape (N >= 1,), got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("binary logits must contain only finite values (no NaN or Inf)")
    if labels is None:
        return z, None
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) != len(z):
        raise ValueError(f"binary labels must have shape ({len(z)},), got {y.shape}")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("binary labels must be in {0, 1}")
    return z, y


def _sigmoid_stable(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    exp_neg_abs = np.exp(-np.abs(s))
    return np.where(s >= 0.0, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs))


class PlattScaler:
    """Two-parameter post-hoc Platt scaling ``sigma(a * z + b)`` for binary heads.

    Constrains ``a in [exp(-5), exp(5)]`` so calibrated probabilities remain
    strictly monotonic in ``z`` (preserving AUROC), while fitting ``b in [-10, 10]``
    to correct threshold/prevalence bias at fixed operating thresholds such as
    ``tau_inj = 0.50`` and ``tau_sens = 0.55``. Includes mild L2 regularization
    ``reg * ((a - 1)^2 + b^2)`` so linearly separable calibration splits converge
    uniquely without parameter blow-up.
    """

    def __init__(self, init_scale: float = 1.0, init_bias: float = 0.0, reg: float = 1e-4) -> None:
        self.scale: float = _validate_temperature(init_scale)
        if not math.isfinite(init_bias):
            raise ValueError(f"init_bias must be finite, got {init_bias!r}")
        if not math.isfinite(reg) or reg < 0.0:
            raise ValueError(f"reg must be finite and >= 0, got {reg!r}")
        self.bias: float = float(init_bias)
        self.reg: float = float(reg)
        self.n_iter_: int = 0
        self.converged_: bool = False

    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        max_iter: int = 200,
    ) -> PlattScaler:
        """Fit ``(scale, bias)`` on a held-out calibration split."""
        z, y_int = _validate_binary_logits_and_labels(logits, labels)
        assert y_int is not None
        y = y_int.astype(np.float64)
        a_min, a_max = float(np.exp(-5.0)), float(np.exp(5.0))
        b_min, b_max = -10.0, 10.0
        reg = self.reg

        def loss_grad_hess(a: float, b: float) -> tuple[float, np.ndarray, np.ndarray]:
            s = a * z + b
            # Exact log-space BCE: max(s, 0) - y * s + log1p(exp(-|s|))
            bce = np.maximum(s, 0.0) - y * s + np.log1p(np.exp(-np.abs(s)))
            loss = float(np.mean(bce)) + 0.5 * reg * ((a - 1.0) ** 2 + b * b)
            p = _sigmoid_stable(s)
            diff = p - y
            g_a = float(np.mean(diff * z)) + reg * (a - 1.0)
            g_b = float(np.mean(diff)) + reg * b
            w = p * (1.0 - p)
            h_aa = float(np.mean(w * z * z)) + reg + 1e-12
            h_ab = float(np.mean(w * z))
            h_bb = float(np.mean(w)) + reg + 1e-12
            grad = np.array([g_a, g_b], dtype=np.float64)
            hess = np.array([[h_aa, h_ab], [h_ab, h_bb]], dtype=np.float64)
            return loss, grad, hess

        try:
            from scipy.optimize import minimize

            def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
                a_v = float(np.clip(params[0], a_min, a_max))
                b_v = float(np.clip(params[1], b_min, b_max))
                val, grad, _ = loss_grad_hess(a_v, b_v)
                return val, grad

            res = minimize(
                obj,
                x0=np.array([np.clip(self.scale, a_min, a_max), np.clip(self.bias, b_min, b_max)]),
                method="L-BFGS-B",
                jac=True,
                bounds=[(a_min, a_max), (b_min, b_max)],
                options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-9},
            )
            self.scale = float(np.clip(res.x[0], a_min, a_max))
            self.bias = float(np.clip(res.x[1], b_min, b_max))
            self.n_iter_ = int(res.nit)
            self.converged_ = bool(res.success)
        except ModuleNotFoundError:
            # Pure-NumPy damped projected Newton-Raphson on the strictly convex 2-DoF objective
            a_cur = float(np.clip(self.scale, a_min, a_max))
            b_cur = float(np.clip(self.bias, b_min, b_max))
            converged = False
            it = 0
            for it in range(1, max_iter + 1):
                cur_loss, grad, hess = loss_grad_hess(a_cur, b_cur)
                # Projected gradient norm check at box boundaries
                pg_a = 0.0 if ((a_cur <= a_min and grad[0] > 0) or (a_cur >= a_max and grad[0] < 0)) else grad[0]
                pg_b = 0.0 if ((b_cur <= b_min and grad[1] > 0) or (b_cur >= b_max and grad[1] < 0)) else grad[1]
                if max(abs(pg_a), abs(pg_b)) < 1e-9:
                    converged = True
                    break
                step = -np.linalg.solve(hess, grad)
                alpha = 1.0
                accepted = False
                for _ in range(30):
                    a_try = float(np.clip(a_cur + alpha * step[0], a_min, a_max))
                    b_try = float(np.clip(b_cur + alpha * step[1], b_min, b_max))
                    new_loss, _, _ = loss_grad_hess(a_try, b_try)
                    delta = np.array([a_try - a_cur, b_try - b_cur], dtype=np.float64)
                    if new_loss <= cur_loss + 1e-4 * float(np.dot(grad, delta)) + 1e-15:
                        a_cur, b_cur = a_try, b_try
                        accepted = True
                        if np.max(np.abs(delta)) < 1e-11:
                            converged = True
                        break
                    alpha *= 0.5
                if not accepted or converged:
                    converged = True
                    break
            self.scale = a_cur
            self.bias = b_cur
            self.n_iter_ = it
            self.converged_ = converged
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated binary probabilities in ``[0, 1]``."""
        z, _ = _validate_binary_logits_and_labels(logits)
        return _sigmoid_stable(self.scale * z + self.bias)


def compute_risk_coverage_aurc(
    confidences: np.ndarray,
    correct: np.ndarray,
    num_curve_points: int = 20,
) -> dict[str, Any]:
    """Compute exact tie-invariant Area Under the Risk-Coverage Curve (AURC) and E-AURC.

    Following Geifman & El-Yaniv (2017), sweeps coverage ``k / N`` from highest to
    lowest confidence and averages empirical selective 0-1 error across all ``N``
    operating points. Exact confidence ties are averaged within each tie group so
    the result is strictly invariant to input row permutation.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    if conf.ndim != 1 or len(conf) == 0 or corr.shape != conf.shape:
        raise ValueError("confidences and correct must be matching non-empty 1D arrays")
    if not np.all(np.isfinite(conf)) or np.any(conf < 0.0) or np.any(conf > 1.0 + 1e-9):
        raise ValueError("confidences must be finite values in [0, 1]")
    if np.any((corr != 0.0) & (corr != 1.0)):
        raise ValueError("correct must contain binary {0, 1} indicators")

    n = len(conf)
    errors = 1.0 - corr
    order = np.argsort(-conf, kind="mergesort")
    sorted_conf = conf[order]
    sorted_err = errors[order].copy()

    # Make selective risk strictly invariant to arbitrary ordering inside confidence ties
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and sorted_conf[end] == sorted_conf[idx]:
            end += 1
        if end - idx > 1:
            sorted_err[idx:end] = float(np.mean(sorted_err[idx:end]))
        idx = end

    k_arr = np.arange(1, n + 1, dtype=np.float64)
    coverages = k_arr / n
    selective_risks = np.cumsum(sorted_err) / k_arr
    aurc = float(np.mean(selective_risks))

    oracle_err = np.sort(errors)  # 0s first, then 1s
    oracle_risks = np.cumsum(oracle_err) / k_arr
    oracle_aurc = float(np.mean(oracle_risks))
    e_aurc = max(0.0, aurc - oracle_aurc)

    sample_indices = np.unique(
        np.linspace(0, n - 1, num=min(max(num_curve_points, 2), n), dtype=int)
    )
    curve = [
        {
            "coverage": round(float(coverages[i]), 6),
            "selective_risk": round(float(selective_risks[i]), 6),
            "threshold": round(float(np.clip(sorted_conf[i], 0.0, 1.0)), 6),
        }
        for i in sample_indices
    ]
    return {
        "aurc": round(aurc, 6),
        "oracle_aurc": round(oracle_aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "full_coverage_risk": round(float(selective_risks[-1]), 6),
        "curve": curve,
    }


def exact_mcnemar_test(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness arrays."""
    ca = np.asarray(correct_a, dtype=np.int64)
    cb = np.asarray(correct_b, dtype=np.int64)
    if ca.ndim != 1 or len(ca) == 0 or ca.shape != cb.shape:
        raise ValueError("correct_a and correct_b must be matching non-empty 1D arrays")
    if np.any((ca != 0) & (ca != 1)) or np.any((cb != 0) & (cb != 1)):
        raise ValueError("correct_a and correct_b must contain binary {0, 1} values")

    n11 = int(np.sum((ca == 1) & (cb == 1)))
    n10 = int(np.sum((ca == 1) & (cb == 0)))
    n01 = int(np.sum((ca == 0) & (cb == 1)))
    n00 = int(np.sum((ca == 0) & (cb == 0)))
    n_disc = n10 + n01

    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(n10, n01)
        log_half_n = -n_disc * math.log(2.0)
        lgamma_n1 = math.lgamma(n_disc + 1.0)
        tail = 0.0
        for j in range(k_min + 1):
            log_pmf = lgamma_n1 - math.lgamma(j + 1.0) - math.lgamma(n_disc - j + 1.0) + log_half_n
            tail += math.exp(log_pmf)
        p_val = min(1.0, 2.0 * tail)

    return {
        "n": len(ca),
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "discordant": n_disc,
        "diff_a_minus_b": round(float(np.mean(ca) - np.mean(cb)), 6),
        "p_value": round(float(p_val), 6),
    }


def stratified_cluster_bootstrap_ci(
    group_ids: list[str] | np.ndarray,
    strata: list[str] | np.ndarray,
    values_a: np.ndarray,
    values_b: np.ndarray | None = None,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified cluster bootstrap over ``group_id`` clusters for means & paired differences.

    Resamples ``G`` clusters with replacement independently within each stratum
    across ``n_boot`` replicates, preserving intra-family correlation and exact
    stratum sizes.
    """
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    va = np.asarray(values_a, dtype=np.float64)
    if va.ndim != 1 or len(va) == 0 or not np.all(np.isfinite(va)):
        raise ValueError("values_a must be a non-empty finite 1D array")
    if len(group_ids) != len(va) or len(strata) != len(va):
        raise ValueError("group_ids, strata, and values_a must have identical length")

    vb: np.ndarray | None = None
    if values_b is not None:
        vb = np.asarray(values_b, dtype=np.float64)
        if vb.shape != va.shape or not np.all(np.isfinite(vb)):
            raise ValueError("values_b must match values_a shape and contain finite values")

    # Aggregate sufficient statistics per unique cluster
    cluster_keys: list[str] = []
    cluster_to_idx: dict[str, int] = {}
    cluster_stratum: list[str] = []
    for gid, st in zip(group_ids, strata, strict=True):
        g_str = str(gid)
        s_str = str(st)
        if g_str not in cluster_to_idx:
            cluster_to_idx[g_str] = len(cluster_keys)
            cluster_keys.append(g_str)
            cluster_stratum.append(s_str)

    n_clusters = len(cluster_keys)
    row_cidx = np.array([cluster_to_idx[str(g)] for g in group_ids], dtype=np.int64)
    c_counts = np.bincount(row_cidx, minlength=n_clusters).astype(np.float64)
    c_sum_a = np.bincount(row_cidx, weights=va, minlength=n_clusters)
    c_sum_b = np.bincount(row_cidx, weights=vb, minlength=n_clusters) if vb is not None else None

    stratum_to_clusters: dict[str, np.ndarray] = {}
    for c_i, s_str in enumerate(cluster_stratum):
        stratum_to_clusters.setdefault(s_str, [])  # type: ignore[arg-type]
    by_s: dict[str, list[int]] = {}
    for c_i, s_str in enumerate(cluster_stratum):
        by_s.setdefault(s_str, []).append(c_i)
    stratum_to_clusters = {s: np.array(idxs, dtype=np.int64) for s, idxs in sorted(by_s.items())}

    rng = np.random.default_rng(seed)
    sampled_parts = [
        c_arr[rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))]
        for c_arr in stratum_to_clusters.values()
    ]
    sampled = np.concatenate(sampled_parts, axis=1)  # shape (n_boot, n_clusters)

    tot_n = np.sum(c_counts[sampled], axis=1)
    boot_a = np.sum(c_sum_a[sampled], axis=1) / tot_n
    lo_p, hi_p = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    out: dict[str, Any] = {
        "n_items": len(va),
        "n_clusters": n_clusters,
        "n_strata": len(stratum_to_clusters),
        "n_boot": n_boot,
        "estimate_a": round(float(np.mean(va)), 6),
        "ci95_a": [
            round(float(np.percentile(boot_a, lo_p)), 6),
            round(float(np.percentile(boot_a, hi_p)), 6),
        ],
    }
    if c_sum_b is not None and vb is not None:
        boot_b = np.sum(c_sum_b[sampled], axis=1) / tot_n
        diff = boot_a - boot_b
        # Two-sided bootstrap p-value against 0 difference
        p_le = float(np.mean(diff <= 0.0))
        p_ge = float(np.mean(diff >= 0.0))
        p_boot = min(1.0, 2.0 * min(p_le, p_ge))
        out.update(
            {
                "estimate_b": round(float(np.mean(vb)), 6),
                "ci95_b": [
                    round(float(np.percentile(boot_b, lo_p)), 6),
                    round(float(np.percentile(boot_b, hi_p)), 6),
                ],
                "diff_a_minus_b": round(float(np.mean(va) - np.mean(vb)), 6),
                "ci95_diff": [
                    round(float(np.percentile(diff, lo_p)), 6),
                    round(float(np.percentile(diff, hi_p)), 6),
                ],
                "p_boot_two_sided": round(p_boot, 6),
            }
        )
    return out

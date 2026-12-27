"""Stage 3a: Per-type Temperature Scaling, Isotonic Regression, ECE, and Wilson LCB threshold fitting."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from cmcv.schemas import ClaimType


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width [0, 1] bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score (mean squared probability error) over [0, 1] probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def fit_attribute_kappa(
    cos_sim_dicts: Sequence[dict[str, float]],
    claimed_attrs: Sequence[str],
    alternatives_list: Sequence[Sequence[str]],
    labels: Sequence[int],
    bounds: tuple[float, float] = (0.5, 150.0),
) -> float:
    """Fit Eq. 4 softmax scale kappa on calibration data by minimizing binary NLL."""
    if len(cos_sim_dicts) < 2 or len(set(labels)) < 2:
        return 12.0
    y = np.asarray(labels, dtype=np.float64)

    def nll(kappa: float) -> float:
        losses = []
        for sims, attr, alts, yi in zip(cos_sim_dicts, claimed_attrs, alternatives_list, y, strict=True):
            cands = [attr] + [a for a in alts if a != attr]
            if len(cands) < 2:
                continue
            logits = np.array([kappa * float(sims.get(c, 0.0)) for c in cands], dtype=np.float64)
            logits -= np.max(logits)
            exps = np.exp(logits)
            p_hat = float(np.clip(exps[0] / np.sum(exps), 1e-6, 1.0 - 1e-6))
            losses.append(-(yi * math.log(p_hat) + (1.0 - yi) * math.log(1.0 - p_hat)))
        return float(np.mean(losses)) if losses else 0.0

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Compute Wilson score lower confidence bound for binomial proportion."""
    if total <= 0:
        return 0.0
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return float(max(0.0, (center - margin) / denom))


def fit_wilson_lcb_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    target_precision: float = 0.95,
    z: float = 1.96,
    fallback_threshold: float = 0.70,
) -> float:
    """Select minimum threshold tau such that Wilson LCB on precision >= target_precision."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(s) == 0:
        return fallback_threshold
    candidates = sorted(set(float(v) for v in s))
    for thresh in candidates:
        mask = s >= thresh
        total = int(np.sum(mask))
        if total == 0:
            continue
        successes = int(np.sum(y[mask] == 1))
        if wilson_lower_bound(successes, total, z=z) >= target_precision:
            return float(thresh)
    return float(max(candidates[-1], fallback_threshold))


class TemperatureScaler:
    """Single-parameter logit temperature scaling T > 0 minimizing binary NLL."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)
        self.fitted = False

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> TemperatureScaler:
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if len(p) < 2 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            self.fitted = True
            return self

        logits = _logit(p)

        def nll(temp: float) -> float:
            q = _clip_prob(_sigmoid(logits / max(1e-3, temp)))
            return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        self.fitted = True
        return self

    def transform(self, probs: Sequence[float] | float) -> np.ndarray | float:
        is_scalar = isinstance(probs, (int, float, np.floating))
        arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
        out = _sigmoid(_logit(arr) / max(1e-3, self.temperature))
        return float(out[0]) if is_scalar else out


class IsotonicCalibrator:
    """Non-parametric Pool Adjacent Violators (PAV) isotonic regression calibrator."""

    def __init__(self) -> None:
        self.x_knots: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.y_vals: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.fitted = False

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> IsotonicCalibrator:
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if len(p) == 0:
            self.fitted = True
            return self

        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        y_sorted = y[order]

        # Aggregate identical x values
        uniq_x, inv = np.unique(p_sorted, return_inverse=True)
        sums = np.bincount(inv, weights=y_sorted)
        counts = np.bincount(inv).astype(np.float64)

        # PAV algorithm
        blocks: list[list[float]] = [[float(s), float(c), float(x), float(x)] for s, c, x in zip(sums, counts, uniq_x, strict=True)]
        i = 0
        while i < len(blocks) - 1:
            mean_i = blocks[i][0] / blocks[i][1]
            mean_next = blocks[i + 1][0] / blocks[i + 1][1]
            if mean_i > mean_next:
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks[i][3] = blocks[i + 1][3]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1

        xs: list[float] = []
        ys: list[float] = []
        for s_val, c_val, x_min, x_max in blocks:
            val = float(max(0.0, min(1.0, s_val / c_val)))
            xs.append(x_min)
            ys.append(val)
            if x_max > x_min:
                xs.append(x_max)
                ys.append(val)

        self.x_knots = np.asarray(xs, dtype=np.float64)
        self.y_vals = np.asarray(ys, dtype=np.float64)
        self.fitted = True
        return self

    def transform(self, probs: Sequence[float] | float) -> np.ndarray | float:
        is_scalar = isinstance(probs, (int, float, np.floating))
        arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
        out = np.interp(arr, self.x_knots, self.y_vals)
        out = np.clip(out, 0.0, 1.0)
        return float(out[0]) if is_scalar else out


class PerTypeCalibrator:
    """Manages per-ClaimType calibrators for sigma+ and sigma- and Wilson LCB thresholds."""

    def __init__(self, method: str = "temperature") -> None:
        if method not in {"temperature", "isotonic"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.pos_calibrators: dict[ClaimType, TemperatureScaler | IsotonicCalibrator] = {}
        self.neg_calibrators: dict[ClaimType, TemperatureScaler | IsotonicCalibrator] = {}
        self.fitted_theta_plus: dict[ClaimType, float] = {}
        self.fitted_theta_plus_by_scope: dict[tuple[ClaimType, int], float] = {}
        self.fitted_theta_minus: dict[ClaimType, float] = {}
        self.fitted_kappa: float | None = None

    def _new_calibrator(self) -> TemperatureScaler | IsotonicCalibrator:
        return TemperatureScaler() if self.method == "temperature" else IsotonicCalibrator()

    def fit_type(
        self,
        claim_type: ClaimType,
        raw_sigma_plus: Sequence[float],
        pos_labels: Sequence[int],
        raw_sigma_minus: Sequence[float],
        neg_labels: Sequence[int],
        target_epsilon: float = 0.05,
        wilson_z: float = 1.96,
        scope_sizes: Sequence[int] | None = None,
    ) -> dict[str, float]:
        """Fit positive/negative calibrators and Wilson LCB thresholds for one ClaimType.

        Strictly excludes unjudgeable (0.0, 0.0) pairs from temperature/isotonic fitting so
        abstention zeros do not distort logit-space scaling.
        """
        rp = np.asarray(raw_sigma_plus, dtype=np.float64)
        pl = np.asarray(pos_labels, dtype=np.int64)
        rm = np.asarray(raw_sigma_minus, dtype=np.float64)
        nl = np.asarray(neg_labels, dtype=np.int64)

        judgeable = ~((rp == 0.0) & (rm == 0.0)) if len(rp) == len(rm) else np.ones(len(rp), dtype=bool)
        if np.any(judgeable) and len(rp) == len(rm):
            pos_mask = judgeable & (rp > 0.0)
            neg_mask = judgeable & (rm > 0.0)
            fit_rp, fit_pl = (rp[pos_mask], pl[pos_mask]) if np.sum(pos_mask) >= 2 else (rp[judgeable], pl[judgeable])
            fit_rm, fit_nl = (rm[neg_mask], nl[neg_mask]) if np.sum(neg_mask) >= 2 else (rm[judgeable], nl[judgeable])
        else:
            fit_rp, fit_pl = rp, pl
            fit_rm, fit_nl = rm, nl

        pos_cal = self._new_calibrator().fit(fit_rp, fit_pl)
        neg_cal = self._new_calibrator().fit(fit_rm, fit_nl)
        self.pos_calibrators[claim_type] = pos_cal
        self.neg_calibrators[claim_type] = neg_cal

        cal_pos = np.where(fit_rp > 0.0, pos_cal.transform(fit_rp), 0.0) if len(fit_rp) else np.array([])
        cal_neg = np.where(fit_rm > 0.0, neg_cal.transform(fit_rm), 0.0) if len(fit_rm) else np.array([])

        theta_p = fit_wilson_lcb_threshold(
            cal_pos, fit_pl, target_precision=1.0 - target_epsilon, z=wilson_z
        )
        theta_m = fit_wilson_lcb_threshold(
            cal_neg, fit_nl, target_precision=1.0 - target_epsilon, z=wilson_z
        )
        self.fitted_theta_plus[claim_type] = theta_p
        self.fitted_theta_minus[claim_type] = theta_m

        # Empirical per-scope thresholds theta_tau^+(|J_i|) when calibration includes scope sizes
        if scope_sizes is not None and len(scope_sizes) == len(rp):
            ss = np.asarray(scope_sizes, dtype=np.int64)
            all_cal_p = np.where(rp > 0.0, pos_cal.transform(rp), 0.0)
            for k_val in sorted(set(int(x) for x in ss)):
                kmask = judgeable & (ss == k_val) & (rp > 0.0)
                if int(np.sum(kmask)) >= 10:
                    self.fitted_theta_plus_by_scope[(claim_type, k_val)] = fit_wilson_lcb_threshold(
                        all_cal_p[kmask],
                        pl[kmask],
                        target_precision=1.0 - target_epsilon,
                        z=wilson_z,
                        fallback_threshold=theta_p,
                    )

        return {
            "n_fit_pos": float(len(fit_rp)),
            "n_fit_neg": float(len(fit_rm)),
            "ece_pos_before": compute_ece(fit_rp, fit_pl),
            "ece_pos_after": compute_ece(cal_pos, fit_pl),
            "brier_pos_before": compute_brier(fit_rp, fit_pl),
            "brier_pos_after": compute_brier(cal_pos, fit_pl),
            "ece_neg_before": compute_ece(fit_rm, fit_nl),
            "ece_neg_after": compute_ece(cal_neg, fit_nl),
            "brier_neg_before": compute_brier(fit_rm, fit_nl),
            "brier_neg_after": compute_brier(cal_neg, fit_nl),
            "theta_plus": theta_p,
            "theta_minus": theta_m,
        }

    def to_dict(self) -> dict[str, object]:
        """Serialize fitted calibrators and thresholds to a JSON-safe dictionary."""
        out: dict[str, object] = {
            "method": self.method,
            "fitted_kappa": self.fitted_kappa,
            "fitted_theta_plus": {k.value: v for k, v in self.fitted_theta_plus.items()},
            "fitted_theta_minus": {k.value: v for k, v in self.fitted_theta_minus.items()},
            "fitted_theta_plus_by_scope": {
                f"{k.value}:{s}": v for (k, s), v in self.fitted_theta_plus_by_scope.items()
            },
            "pos_calibrators": {},
            "neg_calibrators": {},
        }
        for name, mapping in (("pos_calibrators", self.pos_calibrators), ("neg_calibrators", self.neg_calibrators)):
            ser: dict[str, object] = {}
            for ct, cal in mapping.items():
                if isinstance(cal, TemperatureScaler):
                    ser[ct.value] = {"type": "temperature", "temperature": cal.temperature}
                else:
                    ser[ct.value] = {
                        "type": "isotonic",
                        "x_knots": cal.x_knots.tolist(),
                        "y_vals": cal.y_vals.tolist(),
                    }
            out[name] = ser
        return out

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PerTypeCalibrator:
        """Restore a fitted PerTypeCalibrator from JSON dict."""
        inst = cls(method=str(data.get("method", "temperature")))
        fk = data.get("fitted_kappa")
        if fk is not None:
            inst.fitted_kappa = float(fk)
        for ct_k, val in dict(data.get("fitted_theta_plus", {})).items():  # type: ignore[arg-type]
            inst.fitted_theta_plus[ClaimType(ct_k)] = float(val)
        for ct_k, val in dict(data.get("fitted_theta_minus", {})).items():  # type: ignore[arg-type]
            inst.fitted_theta_minus[ClaimType(ct_k)] = float(val)
        for ks, val in dict(data.get("fitted_theta_plus_by_scope", {})).items():  # type: ignore[arg-type]
            ct_k, sc = str(ks).split(":", 1)
            inst.fitted_theta_plus_by_scope[(ClaimType(ct_k), int(sc))] = float(val)
        for name, target in (("pos_calibrators", inst.pos_calibrators), ("neg_calibrators", inst.neg_calibrators)):
            for ct_k, payload in dict(data.get(name, {})).items():  # type: ignore[arg-type]
                ct = ClaimType(ct_k)
                if payload["type"] == "temperature":
                    ts = TemperatureScaler(temperature=float(payload["temperature"]))
                    ts.fitted = True
                    target[ct] = ts
                else:
                    iso = IsotonicCalibrator()
                    iso.x_knots = np.asarray(payload["x_knots"], dtype=np.float64)
                    iso.y_vals = np.asarray(payload["y_vals"], dtype=np.float64)
                    iso.fitted = True
                    target[ct] = iso
        return inst

    def calibrate_scores(
        self,
        claim_type: ClaimType,
        sigma_plus: float,
        sigma_minus: float,
    ) -> tuple[float, float]:
        """Calibrate dual scores while strictly preserving the (0.0, 0.0) unjudgeable invariant."""
        if sigma_plus == 0.0 and sigma_minus == 0.0:
            return 0.0, 0.0
        cal_p = sigma_plus
        cal_m = sigma_minus
        if claim_type in self.pos_calibrators and sigma_plus > 0.0:
            cal_p = float(self.pos_calibrators[claim_type].transform(sigma_plus))
        if claim_type in self.neg_calibrators and sigma_minus > 0.0:
            cal_m = float(self.neg_calibrators[claim_type].transform(sigma_minus))
        return max(0.0, min(1.0, cal_p)), max(0.0, min(1.0, cal_m))

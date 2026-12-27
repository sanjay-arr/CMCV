"""Evaluation metrics for CMCV (Section 5, Tables 5-6, and Eq. 10)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

from cmcv.calibration import compute_brier, compute_ece
from cmcv.schemas import ClaimType, Verdict


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_prf_for_verdict(
    preds: Sequence[Verdict],
    golds: Sequence[Verdict],
    target: Verdict,
) -> dict[str, float]:
    """Compute Precision, Recall, and F1 for a specific Verdict class."""
    tp = sum(1 for p, g in zip(preds, golds, strict=True) if p == target and g == target)
    fp = sum(1 for p, g in zip(preds, golds, strict=True) if p == target and g != target)
    fn = sum(1 for p, g in zip(preds, golds, strict=True) if p != target and g == target)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1, "support": sum(1 for g in golds if g == target)}


def abstention_accuracy(preds: Sequence[Verdict], golds: Sequence[Verdict]) -> float:
    """Abstention Accuracy: fraction of gold-Unverifiable claims predicted as Unverifiable,
    and overall binary abstention agreement when gold contains both judgeable and unjudgeable."""
    unv_gold = [i for i, g in enumerate(golds) if g == Verdict.UNVERIFIABLE]
    if not unv_gold:
        # Fall back to exact match accuracy on abstention indicator
        matches = sum(
            1
            for p, g in zip(preds, golds, strict=True)
            if (p == Verdict.UNVERIFIABLE) == (g == Verdict.UNVERIFIABLE)
        )
        return _safe_div(matches, len(golds))
    correct_unv = sum(1 for i in unv_gold if preds[i] == Verdict.UNVERIFIABLE)
    return _safe_div(correct_unv, len(unv_gold))


def false_correction_rate(preds: Sequence[Verdict], golds: Sequence[Verdict]) -> float:
    """False-Correction Rate (FCR): fraction of truly Supported claims erroneously flagged Contradicted."""
    sup_indices = [i for i, g in enumerate(golds) if g == Verdict.SUPPORTED]
    if not sup_indices:
        return 0.0
    false_corr = sum(1 for i in sup_indices if preds[i] == Verdict.CONTRADICTED)
    return _safe_div(false_corr, len(sup_indices))


def false_edit_rate(preds: Sequence[Verdict], golds: Sequence[Verdict]) -> float:
    """Strict False-Edit Rate: fraction of truly Supported claims wrongly edited OR hedged (pred != Supported)."""
    sup_indices = [i for i, g in enumerate(golds) if g == Verdict.SUPPORTED]
    if not sup_indices:
        return 0.0
    wrong_edits = sum(1 for i in sup_indices if preds[i] != Verdict.SUPPORTED)
    return _safe_div(wrong_edits, len(sup_indices))


def confusion_matrix_3x3(
    preds: Sequence[Verdict],
    golds: Sequence[Verdict],
) -> dict[str, dict[str, int]]:
    """Return 3x3 confusion matrix indexed by [gold_verdict][pred_verdict]."""
    labels = [Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.UNVERIFIABLE]
    mat: dict[str, dict[str, int]] = {
        g.value: {p.value: 0 for p in labels} for g in labels
    }
    for p, g in zip(preds, golds, strict=True):
        mat[g.value][p.value] += 1
    return mat


def per_claim_type_metrics(
    preds: Sequence[Verdict],
    golds: Sequence[Verdict],
    claim_types: Sequence[ClaimType | str],
    confidences: Sequence[float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute claim-level metrics stratified by ClaimType (obj, attr, cnt, spa, ocr)."""
    grouped: dict[str, list[int]] = {}
    for i, ct in enumerate(claim_types):
        key = ct.value if isinstance(ct, ClaimType) else str(ct)
        grouped.setdefault(key, []).append(i)
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(grouped):
        idxs = grouped[key]
        sub_p = [preds[i] for i in idxs]
        sub_g = [golds[i] for i in idxs]
        sub_c = [confidences[i] for i in idxs] if confidences is not None else None
        out[key] = summarize_claim_metrics(sub_p, sub_g, confidences=sub_c)
    return out


def paired_bootstrap_diff_ci(
    preds_a: Sequence[Verdict],
    preds_b: Sequence[Verdict],
    golds: Sequence[Verdict],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for accuracy(A) - accuracy(B)."""
    a = np.asarray([1.0 if p == g else 0.0 for p, g in zip(preds_a, golds, strict=True)], dtype=np.float64)
    b = np.asarray([1.0 if p == g else 0.0 for p, g in zip(preds_b, golds, strict=True)], dtype=np.float64)
    diff = a - b
    pt, lo, hi = bootstrap_ci(diff, n_boot=n_boot, ci=ci, seed=seed)
    return {"delta_accuracy": pt, "ci_low": lo, "ci_high": hi}


def char_span_iou(pred_span: tuple[int, int], gold_span: tuple[int, int]) -> float:
    """Character-level Span Intersection-over-Union."""
    ps, pe = pred_span
    gs, ge = gold_span
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(0, pe - ps) + max(0, ge - gs) - inter
    return _safe_div(inter, union)


def cohens_kappa(y1: Sequence[Any], y2: Sequence[Any]) -> float:
    """Compute Cohen's kappa inter-rater agreement between two label sequences."""
    if len(y1) != len(y2) or not y1:
        return 0.0
    labels = sorted(set(y1) | set(y2), key=str)
    idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=np.float64)
    for a, b in zip(y1, y2, strict=True):
        mat[idx[a], idx[b]] += 1.0
    n = float(len(y1))
    p_o = float(np.trace(mat) / n)
    row_m = np.sum(mat, axis=1) / n
    col_m = np.sum(mat, axis=0) / n
    p_e = float(np.sum(row_m * col_m))
    if abs(1.0 - p_e) <= 1e-12:
        return 1.0 if abs(p_o - 1.0) <= 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (point_estimate, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(stat_fn(arr))
    if len(arr) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    n = len(arr)
    stats = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        stats[i] = float(stat_fn(sample))
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(stats, alpha))
    hi = float(np.quantile(stats, 1.0 - alpha))
    return point, lo, hi


def paired_mcnemar_test(
    preds_a: Sequence[Verdict],
    preds_b: Sequence[Verdict],
    golds: Sequence[Verdict],
) -> dict[str, float]:
    """Exact paired McNemar test comparing correctness of system A vs system B."""
    b_only = 0  # A right, B wrong
    c_only = 0  # A wrong, B right
    for pa, pb, g in zip(preds_a, preds_b, golds, strict=True):
        a_ok = pa == g
        b_ok = pb == g
        if a_ok and not b_ok:
            b_only += 1
        elif not a_ok and b_ok:
            c_only += 1
    n_disc = b_only + c_only
    if n_disc == 0:
        return {"n_discordant": 0, "a_better": 0, "b_better": 0, "p_value": 1.0}
    res = binomtest(min(b_only, c_only), n_disc, p=0.5, alternative="two-sided")
    return {
        "n_discordant": n_disc,
        "a_better": b_only,
        "b_better": c_only,
        "p_value": float(res.pvalue),
    }


def paired_wilcoxon_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test on continuous per-sample metrics."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, pval = wilcoxon(a, b, zero_method="wilcox")
    return {"statistic": float(stat), "p_value": float(pval)}


def history_induced_drift_rate(
    sys_errors: Sequence[Sequence[int]],
    oracle_errors: Sequence[Sequence[int]],
) -> float:
    """Compute History-Induced Drift Rate DR (Eq. 10).

    DR = (1 / (N * (T - 1))) * sum_{n=1}^N sum_{t=2}^T I[E(y_{n,t}^sys) > 0 and E(y_{n,t}^*) == 0]
    where index 0 corresponds to turn t=1 and indices 1..T-1 correspond to turns t=2..T.
    """
    n_dialogues = len(sys_errors)
    if n_dialogues == 0 or len(oracle_errors) != n_dialogues:
        return 0.0

    drift_events = 0
    total_followup_turns = 0
    for s_turns, o_turns in zip(sys_errors, oracle_errors, strict=True):
        if len(s_turns) != len(o_turns):
            raise ValueError("Each dialogue must have equal number of system and oracle turns.")
        if len(s_turns) < 2:
            continue
        for t in range(1, len(s_turns)):
            total_followup_turns += 1
            if s_turns[t] > 0 and o_turns[t] == 0:
                drift_events += 1
    return _safe_div(drift_events, total_followup_turns)


def summarize_claim_metrics(
    preds: Sequence[Verdict],
    golds: Sequence[Verdict],
    confidences: Sequence[float] | None = None,
    pred_spans: Sequence[tuple[int, int]] | None = None,
    gold_spans: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute complete Section 5 claim-level evaluation metrics."""
    contradicted = compute_prf_for_verdict(preds, golds, Verdict.CONTRADICTED)
    supported = compute_prf_for_verdict(preds, golds, Verdict.SUPPORTED)
    unverifiable = compute_prf_for_verdict(preds, golds, Verdict.UNVERIFIABLE)
    abst_acc = abstention_accuracy(preds, golds)
    fcr = false_correction_rate(preds, golds)
    fcr_any = false_edit_rate(preds, golds)
    exact_acc = _safe_div(sum(1 for p, g in zip(preds, golds, strict=True) if p == g), len(golds))

    n_judged = sum(1 for p in preds if p != Verdict.UNVERIFIABLE)
    coverage = _safe_div(n_judged, len(golds))
    sel_acc = _safe_div(
        sum(1 for p, g in zip(preds, golds, strict=True) if p != Verdict.UNVERIFIABLE and p == g),
        n_judged,
    )
    present_f1s = [
        m["f1"]
        for m in (supported, contradicted, unverifiable)
        if m["support"] > 0
    ]
    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0

    # Raw claim error rate before vs after mitigation (assuming Contradicted claims get fixed/excised
    # when predicted Contradicted, and Supported claims stay untouched unless falsely contradicted)
    raw_err_rate = _safe_div(sum(1 for g in golds if g == Verdict.CONTRADICTED), len(golds))
    post_err_rate = _safe_div(
        sum(
            1
            for p, g in zip(preds, golds, strict=True)
            if (g == Verdict.CONTRADICTED and p == Verdict.SUPPORTED)
            or (g == Verdict.SUPPORTED and p == Verdict.CONTRADICTED)
        ),
        len(golds),
    )

    correct_indicators = [1.0 if p == g else 0.0 for p, g in zip(preds, golds, strict=True)]
    acc_pt, acc_lo, acc_hi = bootstrap_ci(correct_indicators)

    span_ious = (
        [char_span_iou(ps, gs) for ps, gs in zip(pred_spans, gold_spans, strict=True)]
        if pred_spans is not None and gold_spans is not None
        else []
    )
    mean_span_iou = float(np.mean(span_ious)) if span_ious else 1.0

    ece = 0.0
    brier = 0.0
    if confidences is not None and len(confidences) == len(golds):
        scored_pairs = [
            (c, 1 if p == g else 0)
            for c, p, g in zip(confidences, preds, golds, strict=True)
            if p != Verdict.UNVERIFIABLE
        ]
        if scored_pairs:
            probs_s = [c for c, _ in scored_pairs]
            labels_s = [y for _, y in scored_pairs]
            ece = compute_ece(probs_s, labels_s, n_bins=10)
            brier = compute_brier(probs_s, labels_s)

    return {
        "n_claims": len(golds),
        "exact_accuracy": exact_acc,
        "accuracy_ci95": [acc_lo, acc_hi],
        "macro_f1": macro_f1,
        "coverage": coverage,
        "selective_accuracy": sel_acc,
        "contradicted_precision": contradicted["precision"],
        "contradicted_recall": contradicted["recall"],
        "contradicted_f1": contradicted["f1"],
        "supported_precision": supported["precision"],
        "supported_recall": supported["recall"],
        "supported_f1": supported["f1"],
        "unverifiable_precision": unverifiable["precision"],
        "unverifiable_recall": unverifiable["recall"],
        "unverifiable_f1": unverifiable["f1"],
        "abstention_accuracy": abst_acc,
        "false_correction_rate": fcr,
        "false_edit_rate_any": fcr_any,
        "raw_contradiction_rate": raw_err_rate,
        "post_verification_error_rate": post_err_rate,
        "char_span_iou": mean_span_iou,
        "ece": ece,
        "brier_score": brier,
        "confusion_matrix": confusion_matrix_3x3(preds, golds),
        "point_accuracy": acc_pt,
    }

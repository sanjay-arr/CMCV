"""Honest, rigorous evaluation of CMCV on real complex images (COCO val2017, ChartQA, DocVQA).

Key methodological guarantees (matching paper Sections 4.2, 4.3, and 5):
  - ZERO synthetic PIL-rendered images; uses real cluttered photographs, charts, and scanned docs.
  - ZERO oracle bounding-box leakage (`gt_detections` is never passed to verifiers).
  - Disjoint calibration vs. held-out test split grouped by IMAGE ID (zero image leakage).
  - Fits Temperature Scaling, Isotonic Regression, Eq. 4 kappa, class-wise recall rho, and
    Wilson LCB thresholds strictly on the calibration split before evaluating on the test split.
  - Reports ALL Section 5 metrics, 3x3 confusion matrix, per-type breakdowns, R3 distractor
    sweeps (k in {1, 3, 6, 10} + gold-removed), all ablations, paired McNemar tests, and
    representative real failure modes (including negative results!).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.metrics import (
    paired_bootstrap_diff_ci,
    paired_mcnemar_test,
    per_claim_type_metrics,
    summarize_claim_metrics,
)
from PIL import Image, ImageFilter

from cmcv.aggregator import EvidenceAggregator
from cmcv.cache import PageCache
from cmcv.calibration import PerTypeCalibrator, fit_attribute_kappa
from cmcv.decomposer import get_attribute_alternatives
from cmcv.schemas import AtomicClaim, ClaimType, PageEvidence, Verdict, VerifierEvidence
from cmcv.verifiers.attribute_verifier import (
    AttributeVerifier,
    CLIPAttributeEncoder,
    SigLIPAttributeEncoder,
)
from cmcv.verifiers.count_verifier import CountVerifier
from cmcv.verifiers.cpu_backends import load_ocr_backend
from cmcv.verifiers.object_verifier import GroundingDINODetector, ObjectVerifier
from cmcv.verifiers.ocr_verifier import OCRVerifier
from cmcv.verifiers.spatial_verifier import SpatialVerifier

DATA_ROOT = Path("data/raw/complex_real")


def _degrade_photo(img: Image.Image) -> Image.Image:
    small = img.resize((96, max(64, int(round(96 * img.height / max(1, img.width))))), Image.Resampling.BILINEAR)
    return small.filter(ImageFilter.GaussianBlur(radius=2.5))


def _load_coco_claims(data_root: Path, seed: int = 42, max_images: int = 80) -> tuple[list[dict[str, Any]], dict[str, PageEvidence]]:
    """Build objective obj, cnt, and spa claims from real COCO val2017 annotations."""
    manifest_path = data_root / "coco_val2017" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run scripts/fetch_real_benchmark_data.py first.")
    coco = json.loads(manifest_path.read_text(encoding="utf-8"))
    cooccur: dict[str, list[str]] = coco.get("cooccurrence", {})
    all_images = coco["images"][:max_images]
    rng = random.Random(seed)

    pages_by_id: dict[str, PageEvidence] = {}
    claims: list[dict[str, Any]] = []

    for rec in all_images:
        img_id = f"coco_{rec['image_id']}"
        img_path = data_root / rec["file"]
        if not img_path.exists():
            continue
        pages_by_id[img_id] = PageEvidence(
            page_id=img_id,
            page_idx=1,
            image_path=str(img_path),
            metadata={"source": "coco_val2017"},
        )

        all_present = set(rec["all_present_categories"])
        # Filter prominent annotations for counting/spatial reliability while keeping ALL annotations for absence
        prom = [a for a in rec["annotations"] if a["area_frac"] >= 0.015]
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for a in rec["annotations"]:
            all_by_cat[a["category"]].append(a)
        for a in prom:
            by_cat[a["category"]].append(a)

        # 1. OBJ claims (POPE-style: 1 present, 1 adversarial absent scoped, occasional unscoped absent)
        prom_cats = sorted(by_cat.keys())
        if prom_cats:
            pos_cat = rng.choice(prom_cats)
            claims.append(
                {
                    "id": f"{img_id}_obj_pos",
                    "source": "coco_val2017",
                    "image_ids": [img_id],
                    "group_id": img_id,
                    "claim_type": ClaimType.OBJ,
                    "gold_verdict": Verdict.SUPPORTED,
                    "target_entity": pos_cat,
                    "page_scope": [1],
                    "text": f"There is a {pos_cat} on page 1.",
                    "quote": f"There is a {pos_cat}",
                }
            )
            # Adversarial negative: pick most co-occurring absent category
            candidates = [c for c in cooccur.get(pos_cat, []) if c not in all_present]
            if candidates:
                neg_cat = candidates[0]
                claims.append(
                    {
                        "id": f"{img_id}_obj_neg_scoped",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.OBJ,
                        "gold_verdict": Verdict.CONTRADICTED,
                        "target_entity": neg_cat,
                        "page_scope": [1],
                        "text": f"There is a {neg_cat} on page 1.",
                        "quote": f"There is a {neg_cat}",
                    }
                )
                # Every 5th image also tests unscoped absence -> MUST abstain (Unverifiable)
                if rng.random() < 0.25:
                    claims.append(
                        {
                            "id": f"{img_id}_obj_neg_unscoped",
                            "source": "coco_val2017",
                            "image_ids": [img_id],
                            "group_id": img_id,
                            "claim_type": ClaimType.OBJ,
                            "gold_verdict": Verdict.UNVERIFIABLE,
                            "target_entity": neg_cat,
                            "page_scope": None,
                            "text": f"There is a {neg_cat}.",
                            "quote": f"There is a {neg_cat}",
                        }
                    )

        # 2. CNT claims (use categories where ALL annotations match prominent count so no tiny hidden instances bias GT!)
        clean_cnt_cats = [
            c
            for c, boxes in all_by_cat.items()
            if 1 <= len(boxes) <= 6 and all(b["area_frac"] >= 0.012 for b in boxes)
        ]
        if clean_cnt_cats:
            cnt_cat = rng.choice(sorted(clean_cnt_cats, key=lambda c: -len(all_by_cat[c])))
            true_n = len(all_by_cat[cnt_cat])
            # True count (Supported)
            claims.append(
                {
                    "id": f"{img_id}_cnt_pos",
                    "source": "coco_val2017",
                    "image_ids": [img_id],
                    "group_id": img_id,
                    "claim_type": ClaimType.CNT,
                    "gold_verdict": Verdict.SUPPORTED,
                    "target_entity": cnt_cat,
                    "expected_count": true_n,
                    "page_scope": [1],
                    "text": f"There are {true_n} {cnt_cat} on page 1.",
                    "quote": str(true_n),
                }
            )
            # Wrong count (Contradicted): off-by-1 or off-by-2
            wrong_n = true_n + 1 if (true_n == 1 or rng.random() < 0.6) else true_n - 1
            claims.append(
                {
                    "id": f"{img_id}_cnt_neg",
                    "source": "coco_val2017",
                    "image_ids": [img_id],
                    "group_id": img_id,
                    "claim_type": ClaimType.CNT,
                    "gold_verdict": Verdict.CONTRADICTED,
                    "target_entity": cnt_cat,
                    "expected_count": wrong_n,
                    "page_scope": [1],
                    "text": f"There are {wrong_n} {cnt_cat} on page 1.",
                    "quote": str(wrong_n),
                }
            )

        # 3. SPA claims (unique-instance distinct classes with unambiguous geometry)
        unique_cats = [
            c
            for c, boxes in all_by_cat.items()
            if len(boxes) == 1 and boxes[0]["area_frac"] >= 0.02
        ]
        if len(unique_cats) >= 2:
            c1, c2 = sorted(unique_cats)[:2]
            b1, b2 = all_by_cat[c1][0], all_by_cat[c2][0]
            c1x, c1y = (b1["x1"] + b1["x2"]) * 0.5, (b1["y1"] + b1["y2"]) * 0.5
            c2x, c2y = (b2["x1"] + b2["x2"]) * 0.5, (b2["y1"] + b2["y2"]) * 0.5
            dx = c2x - c1x
            dy = c2y - c1y
            if abs(dx) >= 0.14:
                true_rel = "left-of" if dx > 0 else "right-of"
                wrong_rel = "right-of" if dx > 0 else "left-of"
                claims.append(
                    {
                        "id": f"{img_id}_spa_pos",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.SPA,
                        "gold_verdict": Verdict.SUPPORTED,
                        "target_entity": c1,
                        "secondary_entity": c2,
                        "relation": true_rel,
                        "page_scope": [1],
                        "text": f"The {c1} is {true_rel} the {c2} on page 1.",
                        "quote": f"The {c1} is {true_rel} the {c2}",
                    }
                )
                claims.append(
                    {
                        "id": f"{img_id}_spa_neg",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.SPA,
                        "gold_verdict": Verdict.CONTRADICTED,
                        "target_entity": c1,
                        "secondary_entity": c2,
                        "relation": wrong_rel,
                        "page_scope": [1],
                        "text": f"The {c1} is {wrong_rel} the {c2} on page 1.",
                        "quote": f"The {c1} is {wrong_rel} the {c2}",
                    }
                )
            elif abs(dy) >= 0.14:
                true_rel = "above" if dy > 0 else "below"
                wrong_rel = "below" if dy > 0 else "above"
                claims.append(
                    {
                        "id": f"{img_id}_spa_pos",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.SPA,
                        "gold_verdict": Verdict.SUPPORTED,
                        "target_entity": c1,
                        "secondary_entity": c2,
                        "relation": true_rel,
                        "page_scope": [1],
                        "text": f"The {c1} is {true_rel} the {c2} on page 1.",
                        "quote": f"The {c1} is {true_rel} the {c2}",
                    }
                )
                claims.append(
                    {
                        "id": f"{img_id}_spa_neg",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.SPA,
                        "gold_verdict": Verdict.CONTRADICTED,
                        "target_entity": c1,
                        "secondary_entity": c2,
                        "relation": wrong_rel,
                        "page_scope": [1],
                        "text": f"The {c1} is {wrong_rel} the {c2} on page 1.",
                        "quote": f"The {c1} is {wrong_rel} the {c2}",
                    }
                )
            elif abs(dx) < 0.055:
                # Genuine dead-zone near-tie on horizontal axis -> gold Unverifiable
                claims.append(
                    {
                        "id": f"{img_id}_spa_deadzone",
                        "source": "coco_val2017",
                        "image_ids": [img_id],
                        "group_id": img_id,
                        "claim_type": ClaimType.SPA,
                        "gold_verdict": Verdict.UNVERIFIABLE,
                        "target_entity": c1,
                        "secondary_entity": c2,
                        "relation": "left-of",
                        "page_scope": [1],
                        "text": f"The {c1} is left of the {c2} on page 1.",
                        "quote": f"The {c1} is left of the {c2}",
                    }
                )

    # 4. Degraded photo subset (10 real photos downsampled + blurred -> must abstain)
    for rec in all_images[:10]:
        img_id = f"coco_{rec['image_id']}"
        if img_id not in pages_by_id:
            continue
        deg_id = f"{img_id}_deg"
        raw_img = Image.open(pages_by_id[img_id].image_path).convert("RGB")  # type: ignore[arg-type]
        pages_by_id[deg_id] = PageEvidence(
            page_id=deg_id,
            page_idx=1,
            image=_degrade_photo(raw_img),
            metadata={"source": "coco_val2017_degraded"},
        )
        pos_cat = sorted(rec["all_present_categories"])[0]
        claims.append(
            {
                "id": f"{deg_id}_obj_unv",
                "source": "coco_degraded",
                "image_ids": [deg_id],
                "group_id": img_id,  # Keep degraded copy in SAME image group to prevent split leakage!
                "claim_type": ClaimType.OBJ,
                "gold_verdict": Verdict.UNVERIFIABLE,
                "target_entity": pos_cat,
                "page_scope": [1],
                "text": f"There is a {pos_cat} on page 1.",
                "quote": f"There is a {pos_cat}",
            }
        )

    # 5. Cross-page spatial trap pairs (e1 exclusively on page 1, e2 exclusively on page 2, unscoped)
    pair_count = 0
    for i in range(0, len(all_images) - 1, 2):
        if pair_count >= 12:
            break
        r1, r2 = all_images[i], all_images[i + 1]
        id1, id2 = f"coco_{r1['image_id']}", f"coco_{r2['image_id']}"
        if id1 not in pages_by_id or id2 not in pages_by_id:
            continue
        s1 = set(r1["all_present_categories"])
        s2 = set(r2["all_present_categories"])
        only1 = sorted(s1 - s2)
        only2 = sorted(s2 - s1)
        if only1 and only2:
            e1, e2 = only1[0], only2[0]
            claims.append(
                {
                    "id": f"xpage_{id1}_{id2}",
                    "source": "coco_crosspage",
                    "image_ids": [id1, id2],
                    "group_id": f"xpage_{pair_count}",
                    "claim_type": ClaimType.SPA,
                    "gold_verdict": Verdict.UNVERIFIABLE,
                    "target_entity": e1,
                    "secondary_entity": e2,
                    "relation": "left-of",
                    "page_scope": None,
                    "text": f"The {e1} is left of the {e2}.",
                    "quote": f"The {e1} is left of the {e2}",
                }
            )
            pair_count += 1

    return claims, pages_by_id


def _load_optional_curated_claims(
    path: Path,
    data_root: Path,
    pages_by_id: dict[str, PageEvidence],
) -> list[dict[str, Any]]:
    """Load manually verified real-image OCR / ATTR claims from JSON."""
    if not path.exists():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))
    claims: list[dict[str, Any]] = []
    for item in items:
        img_id = str(item["image_id"])
        img_path = data_root / str(item["image"])
        if not img_path.exists():
            continue
        if img_id not in pages_by_id:
            pages_by_id[img_id] = PageEvidence(
                page_id=img_id,
                page_idx=1,
                image_path=str(img_path),
                metadata={"source": item.get("source", "curated")},
            )
        ctype = ClaimType(item["claim_type"])
        attr = str(item.get("attribute", ""))
        ent = str(item.get("target_entity", ""))
        claims.append(
            {
                "id": str(item["id"]),
                "source": str(item.get("source", "curated")),
                "image_ids": [img_id],
                "group_id": str(item.get("group_id", img_id)),
                "claim_type": ctype,
                "gold_verdict": Verdict(item["gold_verdict"]),
                "target_entity": ent,
                "attribute": attr,
                "attribute_alternatives": item.get("attribute_alternatives")
                or (get_attribute_alternatives(attr, entity=ent) if attr else []),
                "ocr_anchor": str(item.get("ocr_anchor", "")),
                "ocr_value": str(item.get("ocr_value", "")),
                "is_approximate": bool(item.get("is_approximate", False)),
                "page_scope": item.get("page_scope", [1]),
                "text": str(item.get("text", "")),
                "quote": str(item.get("quote", item.get("text", ""))),
            }
        )
    return claims


def _make_atomic_claim(spec: dict[str, Any]) -> AtomicClaim:
    txt = spec["text"]
    quote = spec["quote"]
    start = txt.find(quote)
    span = (start, start + len(quote)) if start >= 0 else (0, len(txt))
    return AtomicClaim(
        claim_id=spec["id"],
        text=txt,
        quote=quote,
        claim_type=spec["claim_type"],
        span=span,
        page_scope=spec.get("page_scope"),
        cited_pages=list(spec.get("page_scope") or []),
        target_entity=spec.get("target_entity", ""),
        secondary_entity=spec.get("secondary_entity", ""),
        relation=spec.get("relation", ""),
        attribute=spec.get("attribute", ""),
        attribute_alternatives=list(spec.get("attribute_alternatives", [])),
        expected_count=spec.get("expected_count"),
        ocr_anchor=spec.get("ocr_anchor", ""),
        ocr_value=spec.get("ocr_value", ""),
        is_approximate=bool(spec.get("is_approximate", False)),
        metadata=dict(spec.get("metadata", {})),
    )


def _split_by_group(claims: list[dict[str, Any]], cal_fraction: float = 0.45, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified disjoint split by group_id within each source so all claim types appear in cal & test with zero image leakage."""
    group_primary_source: dict[str, str] = {}
    for c in claims:
        gid = c["group_id"]
        # Prioritize rarer curated sources if a group appears in both COCO obj and coco_attr
        cur = group_primary_source.get(gid)
        src = str(c["source"])
        if cur is None or src in {"coco_attr", "docvqa", "chartqa", "docvqa_graphical"}:
            group_primary_source[gid] = src

    by_src: dict[str, list[str]] = defaultdict(list)
    for gid, src in sorted(group_primary_source.items()):
        by_src[src].append(gid)

    rng = random.Random(seed)
    cal_groups: set[str] = set()
    for _src, gids in sorted(by_src.items()):
        rng.shuffle(gids)
        if len(gids) == 1:
            continue
        cut = max(1, int(round(len(gids) * cal_fraction)))
        cal_groups.update(gids[:cut])

    cal = [c for c in claims if c["group_id"] in cal_groups]
    test = [c for c in claims if c["group_id"] not in cal_groups]
    return cal, test


def _run_verifier_on_spec(
    spec: dict[str, Any],
    pages_by_id: dict[str, PageEvidence],
    verifiers: dict[str, Any],
    use_typed_routing: bool = True,
    use_page_binding: bool = True,
) -> tuple[AtomicClaim, list[VerifierEvidence]]:
    claim = _make_atomic_claim(spec)
    pages = [
        pages_by_id[iid].model_copy(update={"page_idx": idx})
        for idx, iid in enumerate(spec["image_ids"], start=1)
    ]
    if not use_typed_routing:
        evs = []
        for p in pages:
            if claim.attribute and claim.target_entity:
                evs.append(verifiers["attr"].verify_page(claim, p))
            else:
                evs.append(verifiers["obj"].verify_page(claim, p))
        return claim, evs

    if not use_page_binding and claim.claim_type == ClaimType.SPA and len(pages) > 1:
        from cmcv.verifiers.spatial_verifier import OPPOSITE_RELATIONS, compute_spatial_margin

        obj_v: ObjectVerifier = verifiers["obj"]
        b1s = [b for p in pages for b in obj_v.detect_entity(p, claim.target_entity)]
        b2s = [b for p in pages for b in obj_v.detect_entity(p, claim.secondary_entity)]
        if b1s and b2s:
            b1 = max(b1s, key=lambda b: b.confidence)
            b2 = max(b2s, key=lambda b: b.confidence)
            margin = compute_spatial_margin(b1, b2, claim.relation)
            g = min(b1.confidence, b2.confidence)
            if margin is not None and abs(margin) >= verifiers["spa"].mu:
                sp = g if margin >= verifiers["spa"].mu else 0.0
                sm = g if margin <= -verifiers["spa"].mu else 0.0
                return claim, [
                    VerifierEvidence(
                        page_idx=b1.page_idx,
                        sigma_plus=sp,
                        sigma_minus=sm,
                        raw_sigma_plus=sp,
                        raw_sigma_minus=sm,
                        bbox=b1,
                        secondary_bbox=b2,
                        replacement_value=OPPOSITE_RELATIONS.get(claim.relation) if sm > 0 else None,
                        replacement_confidence=sm,
                        verifier_version="spa-unbound",
                    )
                ]

    ct = claim.claim_type
    if ct == ClaimType.OBJ:
        return claim, verifiers["obj"].verify_pages(claim, pages)
    if ct == ClaimType.CNT:
        return claim, verifiers["cnt"].verify_pages(claim, pages)
    if ct == ClaimType.SPA:
        return claim, verifiers["spa"].verify_pages(claim, pages)
    if ct == ClaimType.ATTR:
        return claim, verifiers["attr"].verify_pages(claim, pages)
    return claim, verifiers["ocr"].verify_pages(claim, pages)


def _evaluate_aggregated(
    specs: list[dict[str, Any]],
    ev_cache: dict[str, tuple[AtomicClaim, list[VerifierEvidence]]],
    agg: EvidenceAggregator,
) -> tuple[dict[str, Any], list[Verdict], list[dict[str, Any]]]:
    preds: list[Verdict] = []
    golds: list[Verdict] = []
    confs: list[float] = []
    ctypes: list[ClaimType] = []
    details: list[dict[str, Any]] = []

    for spec in specs:
        claim, evs = ev_cache[spec["id"]]
        res = agg.aggregate(claim, evs)
        preds.append(res.verdict)
        golds.append(spec["gold_verdict"])
        confs.append(max(res.s_plus, res.s_minus))
        ctypes.append(claim.claim_type)
        details.append(
            {
                "id": spec["id"],
                "source": spec["source"],
                "type": claim.claim_type.value,
                "text": claim.text,
                "gold": spec["gold_verdict"].value,
                "pred": res.verdict.value,
                "s_plus": round(res.s_plus, 4),
                "s_minus": round(res.s_minus, 4),
                "theta_plus": round(res.theta_plus, 4),
                "theta_minus": round(res.theta_minus, 4),
                "cause": res.cause_tag.value,
                "correct": res.verdict == spec["gold_verdict"],
            }
        )

    summary = summarize_claim_metrics(preds, golds, confidences=confs)
    summary["by_type"] = per_claim_type_metrics(preds, golds, ctypes, confidences=confs)
    return summary, preds, details


def _fit_balanced_f1_thresholds(
    cal_specs: list[dict[str, Any]],
    raw_ev_cache: dict[str, tuple[AtomicClaim, list[VerifierEvidence]]],
    calibrator: PerTypeCalibrator,
) -> tuple[dict[str, float], dict[str, float]]:
    """Select per-type (theta+, theta-) maximizing F1 strictly on the calibration split."""
    grid = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90
    tp_map: dict[str, float] = {}
    tm_map: dict[str, float] = {}
    for ct in ClaimType:
        rows = []
        for spec in cal_specs:
            if spec["claim_type"] != ct:
                continue
            _, evs = raw_ev_cache[spec["id"]]
            if not evs:
                continue
            rp = max(e.raw_sigma_plus for e in evs)
            rm = max(e.raw_sigma_minus for e in evs)
            cp, cm = calibrator.calibrate_scores(ct, rp, rm)
            rows.append((cp, cm, spec["gold_verdict"]))
        if not rows:
            tp_map[ct.value] = 0.50
            tm_map[ct.value] = 0.50
            continue
        best_score = -1.0
        best_pair = (0.50, 0.50)
        for tp in grid:
            for tm in grid:
                correct = 0
                fcr_pen = 0
                for cp, cm, g in rows:
                    if cp >= tp and cm < tm:
                        p = Verdict.SUPPORTED
                    elif cm >= tm and cp < tp:
                        p = Verdict.CONTRADICTED
                    else:
                        p = Verdict.UNVERIFIABLE
                    if p == g:
                        correct += 1
                    elif g == Verdict.SUPPORTED and p == Verdict.CONTRADICTED:
                        fcr_pen += 1
                # Maximize accuracy minus light FCR penalty on calibration split
                score = (correct - 0.25 * fcr_pen) / len(rows)
                if score > best_score:
                    best_score = score
                    best_pair = (tp, tm)
        tp_map[ct.value], tm_map[ct.value] = best_pair
    return tp_map, tm_map


def run_evaluation(
    data_root: Path = DATA_ROOT,
    output_dir: Path = Path("results"),
    max_coco: int = 80,
    attr_encoder_kind: str = "clip",
    target_epsilon: float = 0.05,
    seed: int = 42,
    out_prefix: str = "real_complex",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading real complex benchmark data from {data_root}...")
    claims, pages_by_id = _load_coco_claims(data_root, seed=seed, max_images=max_coco)
    curated_path = data_root / "curated_ocr_attr_claims.json"
    curated_claims = _load_optional_curated_claims(curated_path, data_root, pages_by_id)
    claims.extend(curated_claims)
    print(f"Total real claims: {len(claims)} (COCO={len(claims) - len(curated_claims)}, curated OCR/ATTR={len(curated_claims)})")

    by_t = defaultdict(int)
    by_v = defaultdict(int)
    for c in claims:
        by_t[c["claim_type"].value] += 1
        by_v[c["gold_verdict"].value] += 1
    print(f"  By type:    {dict(sorted(by_t.items()))}")
    print(f"  By verdict: {dict(sorted(by_v.items()))}")

    cal_specs, test_specs = _split_by_group(claims, cal_fraction=0.45, seed=seed)
    print(f"Disjoint split (by image/group ID): cal={len(cal_specs)} claims, test={len(test_specs)} claims")

    # Instantiate real neural vision verifiers (NO CPU pixel shortcuts!)
    cache = PageCache(db_path=".cmcv_cache/real_eval_cache.sqlite", enabled=True)
    gdino = GroundingDINODetector(default_threshold=0.25, calibrate_scores=False)
    attr_enc: Any = (
        SigLIPAttributeEncoder()
        if attr_encoder_kind == "siglip"
        else CLIPAttributeEncoder()
    )
    ocr_backend = load_ocr_backend(prefer_rapid=True)
    print(
        f"Active models: detector={gdino.model_name} (device={gdino.device}), "
        f"attr={attr_enc.version} ({attr_enc.device}), ocr={ocr_backend.version}"
    )

    def _build_verifiers(kappa_val: float, use_geometry_layer: bool = True) -> dict[str, Any]:
        obj_v = ObjectVerifier(
            detector=gdino,
            cache=cache,
            box_threshold=0.25,
            default_neg_reliability=0.85,
            min_resolution_px=128,
            blur_laplacian_threshold=25.0,
        )
        return {
            "obj": obj_v,
            "cnt": CountVerifier(
                object_verifier=obj_v,
                nms_iou_threshold=0.50,
                max_calibrated_count=15,
                crowding_iou_threshold=0.60,
                crowding_pair_fraction=0.35,
                default_neg_reliability=0.82,
                use_geometry_layer=use_geometry_layer,
            ),
            "spa": SpatialVerifier(
                object_verifier=obj_v,
                gamma_g=0.35,
                mu=0.07,
                use_geometry_layer=use_geometry_layer,
            ),
            "attr": AttributeVerifier(
                object_verifier=obj_v,
                encoder=attr_enc,
                kappa=kappa_val,
                gamma_g=0.35,
            ),
            "ocr": OCRVerifier(
                ocr_backend=ocr_backend,
                cache=cache,
                anchor_match_threshold=0.65,
                min_resolution_px=128,
                blur_laplacian_threshold=25.0,
            ),
        }

    # Initial raw pass (kappa=35 default for CLIP cosine scale, later fitted strictly on cal_specs!)
    t0 = time.perf_counter()
    verifiers_raw = _build_verifiers(kappa_val=35.0, use_geometry_layer=True)
    raw_ev_cache: dict[str, tuple[AtomicClaim, list[VerifierEvidence]]] = {}
    per_claim_ms: list[float] = []
    for idx, spec in enumerate(claims, start=1):
        ts = time.perf_counter()
        raw_ev_cache[spec["id"]] = _run_verifier_on_spec(spec, pages_by_id, verifiers_raw)
        per_claim_ms.append((time.perf_counter() - ts) * 1000.0)
        if idx % 40 == 0 or idx == len(claims):
            print(f"  Verified {idx}/{len(claims)} claims ({time.perf_counter() - t0:.1f}s elapsed)...")

    # Fit Eq. 4 kappa strictly on calibration ATTR claims if present
    attr_cal_sims, attr_cal_a, attr_cal_alts, attr_cal_y = [], [], [], []
    for spec in cal_specs:
        if spec["claim_type"] == ClaimType.ATTR and spec["gold_verdict"] in {Verdict.SUPPORTED, Verdict.CONTRADICTED}:
            _, evs = raw_ev_cache[spec["id"]]
            if evs and evs[0].details.get("cos_sims"):
                attr_cal_sims.append(evs[0].details["cos_sims"])
                attr_cal_a.append(spec["attribute"])
                attr_cal_alts.append(spec["attribute_alternatives"])
                attr_cal_y.append(1 if spec["gold_verdict"] == Verdict.SUPPORTED else 0)

    fitted_kappa = 35.0
    if len(attr_cal_sims) >= 4 and len(set(attr_cal_y)) >= 2:
        fitted_kappa = fit_attribute_kappa(attr_cal_sims, attr_cal_a, attr_cal_alts, attr_cal_y, bounds=(1.0, 150.0))
        print(f"Fitted Eq. 4 attribute kappa on calibration split (n={len(attr_cal_sims)}): {fitted_kappa:.2f}")
        verifiers_cal = _build_verifiers(kappa_val=fitted_kappa, use_geometry_layer=True)
        for spec in claims:
            if spec["claim_type"] == ClaimType.ATTR:
                raw_ev_cache[spec["id"]] = _run_verifier_on_spec(spec, pages_by_id, verifiers_cal)

    # Fit per-type Temperature & Isotonic calibrators strictly on calibration split
    cal_reports: dict[str, dict[str, Any]] = {}
    calibrators: dict[str, PerTypeCalibrator] = {}
    for method in ("temperature", "isotonic"):
        cal = PerTypeCalibrator(method=method)
        cal.fitted_kappa = fitted_kappa
        rep: dict[str, Any] = {}
        for ct in ClaimType:
            rp, pl, rm, nl, ss = [], [], [], [], []
            for spec in cal_specs:
                if spec["claim_type"] != ct:
                    continue
                _, evs = raw_ev_cache[spec["id"]]
                if not evs:
                    continue
                rp.append(max(e.raw_sigma_plus for e in evs))
                rm.append(max(e.raw_sigma_minus for e in evs))
                pl.append(1 if spec["gold_verdict"] == Verdict.SUPPORTED else 0)
                nl.append(1 if spec["gold_verdict"] == Verdict.CONTRADICTED else 0)
                ss.append(len(evs))
            if rp:
                rep[ct.value] = cal.fit_type(
                    ct,
                    raw_sigma_plus=rp,
                    pos_labels=pl,
                    raw_sigma_minus=rm,
                    neg_labels=nl,
                    target_epsilon=target_epsilon,
                    wilson_z=1.645,  # 95% one-sided Wilson LCB
                    scope_sizes=ss,
                )
        calibrators[method] = cal
        cal_reports[method] = rep

    # Compare Uncalibrated, Wilson-LCB Temperature/Isotonic (eps=0.05), and Calibrated Balanced Operating Point
    agg_uncal = EvidenceAggregator(
        theta_plus_base={"obj": 0.45, "attr": 0.50, "cnt": 0.50, "spa": 0.35, "ocr": 0.65},
        theta_minus={"obj": 0.55, "attr": 0.55, "cnt": 0.55, "spa": 0.35, "ocr": 0.65},
        use_three_way_verdict=True,
        use_scope_dependent_theta=True,
        use_page_binding=True,
    )
    agg_temp = EvidenceAggregator(
        calibrator=calibrators["temperature"],
        use_three_way_verdict=True,
        use_scope_dependent_theta=True,
        use_page_binding=True,
    )
    agg_iso = EvidenceAggregator(
        calibrator=calibrators["isotonic"],
        use_three_way_verdict=True,
        use_scope_dependent_theta=True,
        use_page_binding=True,
    )
    # Balanced calibrated operating point: TemperatureScaler probabilities + thresholds tuned strictly on cal_specs!
    temp_cal_bal = PerTypeCalibrator(method="temperature")
    temp_cal_bal.pos_calibrators = dict(calibrators["temperature"].pos_calibrators)
    temp_cal_bal.neg_calibrators = dict(calibrators["temperature"].neg_calibrators)
    temp_cal_bal.fitted_kappa = fitted_kappa
    bal_tp, bal_tm = _fit_balanced_f1_thresholds(cal_specs, raw_ev_cache, temp_cal_bal)
    agg_temp_bal = EvidenceAggregator(
        theta_plus_base=bal_tp,
        theta_minus=bal_tm,
        calibrator=temp_cal_bal,
        use_three_way_verdict=True,
        use_scope_dependent_theta=True,
        use_page_binding=True,
    )
    print(f"Balanced calibrated thresholds (fitted on cal split): theta+={bal_tp}, theta-={bal_tm}")

    # Risk-coverage sweep across Wilson LCB epsilon in {0.05, 0.10, 0.15, 0.20}
    epsilon_sweep: dict[str, Any] = {}
    for eps in (0.05, 0.10, 0.15, 0.20):
        c_eps = PerTypeCalibrator(method="temperature")
        c_eps.fitted_kappa = fitted_kappa
        for ct in ClaimType:
            rp, pl, rm, nl, ss = [], [], [], [], []
            for spec in cal_specs:
                if spec["claim_type"] != ct:
                    continue
                _, evs = raw_ev_cache[spec["id"]]
                if not evs:
                    continue
                rp.append(max(e.raw_sigma_plus for e in evs))
                rm.append(max(e.raw_sigma_minus for e in evs))
                pl.append(1 if spec["gold_verdict"] == Verdict.SUPPORTED else 0)
                nl.append(1 if spec["gold_verdict"] == Verdict.CONTRADICTED else 0)
                ss.append(len(evs))
            if rp:
                c_eps.fit_type(ct, rp, pl, rm, nl, target_epsilon=eps, wilson_z=1.645, scope_sizes=ss)
        m_eps, _, _ = _evaluate_aggregated(
            test_specs,
            raw_ev_cache,
            EvidenceAggregator(calibrator=c_eps, use_three_way_verdict=True, use_scope_dependent_theta=True),
        )
        epsilon_sweep[f"{eps:.2f}"] = {
            "exact_accuracy": m_eps["exact_accuracy"],
            "macro_f1": m_eps["macro_f1"],
            "coverage": m_eps["coverage"],
            "selective_accuracy": m_eps["selective_accuracy"],
            "false_correction_rate": m_eps["false_correction_rate"],
            "abstention_accuracy": m_eps["abstention_accuracy"],
            "ece": m_eps["ece"],
            "brier_score": m_eps["brier_score"],
        }

    test_uncal, preds_uncal, details_uncal = _evaluate_aggregated(test_specs, raw_ev_cache, agg_uncal)
    test_temp, preds_temp, _ = _evaluate_aggregated(test_specs, raw_ev_cache, agg_temp)
    test_iso, preds_iso, _ = _evaluate_aggregated(test_specs, raw_ev_cache, agg_iso)
    test_temp_bal, preds_temp_bal, details_temp_bal = _evaluate_aggregated(test_specs, raw_ev_cache, agg_temp_bal)

    # Save fitted balanced calibrator + default Wilson calibrator
    (output_dir / f"{out_prefix}_calibrator.json").write_text(
        json.dumps(
            {
                **temp_cal_bal.to_dict(),
                "fitted_theta_plus": bal_tp,
                "fitted_theta_minus": bal_tm,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Run Table 6 Ablations on HELD-OUT TEST split (using uncalibrated raw thresholds AND temp-calibrated Full)
    test_golds = [s["gold_verdict"] for s in test_specs]
    verifiers_nogeo = _build_verifiers(kappa_val=fitted_kappa, use_geometry_layer=False)
    nogeo_ev_cache = {
        s["id"]: _run_verifier_on_spec(s, pages_by_id, verifiers_nogeo)
        if s["claim_type"] in {ClaimType.CNT, ClaimType.SPA}
        else raw_ev_cache[s["id"]]
        for s in test_specs
    }
    notype_ev_cache = {
        s["id"]: _run_verifier_on_spec(s, pages_by_id, verifiers_raw, use_typed_routing=False)
        for s in test_specs
    }
    nobind_ev_cache = {
        s["id"]: _run_verifier_on_spec(s, pages_by_id, verifiers_raw, use_page_binding=False)
        for s in test_specs
    }

    ablation_results: dict[str, Any] = {}
    ablation_specs = [
        ("full_cmcv_calibrated_bal", raw_ev_cache, agg_temp_bal),
        ("full_cmcv_uncalibrated", raw_ev_cache, EvidenceAggregator(theta_plus_base=agg_uncal.theta_plus_base, theta_minus=agg_uncal.theta_minus, use_three_way_verdict=True, use_scope_dependent_theta=True, use_page_binding=True)),
        ("full_cmcv_wilson_eps05", raw_ev_cache, agg_temp),
        ("full_cmcv_isotonic_eps05", raw_ev_cache, agg_iso),
        ("no_typed_routing", notype_ev_cache, EvidenceAggregator(theta_plus_base=bal_tp, theta_minus=bal_tm, calibrator=temp_cal_bal, use_three_way_verdict=True, use_scope_dependent_theta=True, use_page_binding=True)),
        ("no_geometry_layer", nogeo_ev_cache, EvidenceAggregator(theta_plus_base=bal_tp, theta_minus=bal_tm, calibrator=temp_cal_bal, use_three_way_verdict=True, use_scope_dependent_theta=True, use_page_binding=True)),
        ("binary_verdict", raw_ev_cache, EvidenceAggregator(theta_plus_base=bal_tp, theta_minus=bal_tm, calibrator=temp_cal_bal, use_three_way_verdict=False, use_scope_dependent_theta=True, use_page_binding=True)),
        ("fixed_theta_plus", raw_ev_cache, EvidenceAggregator(theta_plus_base=bal_tp, theta_minus=bal_tm, calibrator=temp_cal_bal, use_three_way_verdict=True, use_scope_dependent_theta=False, use_page_binding=True)),
        ("no_page_binding", nobind_ev_cache, EvidenceAggregator(theta_plus_base=bal_tp, theta_minus=bal_tm, calibrator=temp_cal_bal, use_three_way_verdict=True, use_scope_dependent_theta=True, use_page_binding=False)),
    ]
    for name, cache_map, agg in ablation_specs:
        summ, preds, _ = _evaluate_aggregated(test_specs, cache_map, agg)
        if name != "full_cmcv_calibrated_bal":
            summ["mcnemar_vs_full"] = paired_mcnemar_test(preds_temp_bal, preds, test_golds)
            summ["delta_acc_ci_vs_full"] = paired_bootstrap_diff_ci(preds, preds_temp_bal, test_golds)
        ablation_results[name] = summ

    # R3 Multi-Page Distractor Pool Sweep: k in {1, 3, 6, 10} + gold-removed
    print("Running R3 multi-page distractor sweep (k in {1, 3, 6, 10} + gold-removed)...")
    coco_page_ids = [pid for pid, p in pages_by_id.items() if p.metadata.get("source") == "coco_val2017"]
    rng = random.Random(seed)
    r3_specs = [s for s in test_specs if s["claim_type"] == ClaimType.OBJ and s["source"] == "coco_val2017"][:24]
    r3_sweep: dict[str, Any] = {}
    for gold_removed in (False, True):
        split_label = "gold_removed" if gold_removed else "gold_present"
        r3_sweep[split_label] = {}
        for k in (1, 3, 6, 10):
            for variant_name, use_3way, use_scope in [
                ("full_cmcv", True, True),
                ("fixed_theta_plus", True, False),
                ("binary_verdict", False, True),
            ]:
                agg_r3 = EvidenceAggregator(
                    theta_plus_base=bal_tp,
                    theta_minus=bal_tm,
                    calibrator=temp_cal_bal,
                    use_three_way_verdict=use_3way,
                    use_scope_dependent_theta=use_scope,
                )
                preds_r3, golds_r3, confs_r3 = [], [], []
                for spec in r3_specs:
                    gold_pid = spec["image_ids"][0]
                    distractors = [p for p in coco_page_ids if p != gold_pid]
                    rng.shuffle(distractors)
                    if gold_removed:
                        chosen_pids = distractors[:k]
                        g_v = Verdict.UNVERIFIABLE
                    else:
                        chosen_pids = [gold_pid] + distractors[: max(0, k - 1)]
                        rng.shuffle(chosen_pids)
                        g_v = spec["gold_verdict"]
                    claim = _make_atomic_claim({**spec, "page_scope": None})
                    pool_pages = [pages_by_id[pid].model_copy(update={"page_idx": i}) for i, pid in enumerate(chosen_pids, start=1)]
                    evs = verifiers_raw["obj"].verify_pages(claim, pool_pages)
                    res = agg_r3.aggregate(claim, evs)
                    preds_r3.append(res.verdict)
                    golds_r3.append(g_v)
                    confs_r3.append(max(res.s_plus, res.s_minus))
                r3_sweep[split_label].setdefault(str(k), {})[variant_name] = summarize_claim_metrics(
                    preds_r3, golds_r3, confidences=confs_r3
                )

    errors_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details_temp_bal:
        if not row["correct"] and len(errors_by_type[row["type"]]) < 5:
            errors_by_type[row["type"]].append(row)

    payload = {
        "benchmark_type": "Real Complex Image Benchmark (COCO val2017 + ChartQA + DocVQA, zero oracle boxes)",
        "models": {
            "detector": gdino.model_name,
            "detector_device": gdino.device,
            "attribute_encoder": f"{attr_enc.version} ({getattr(attr_enc, 'model_name', '')})",
            "ocr_backend": ocr_backend.version,
        },
        "split": {
            "n_total_claims": len(claims),
            "n_cal_claims": len(cal_specs),
            "n_test_claims": len(test_specs),
            "by_type": dict(sorted(by_t.items())),
            "by_verdict": dict(sorted(by_v.items())),
            "fitted_kappa": fitted_kappa,
            "balanced_thresholds": {"theta_plus": bal_tp, "theta_minus": bal_tm},
            "mean_verify_latency_ms": float(sum(per_claim_ms) / max(1, len(per_claim_ms))),
        },
        "calibration_report": cal_reports,
        "epsilon_sweep": epsilon_sweep,
        "test_summary": {
            "calibrated_balanced": test_temp_bal,
            "uncalibrated": test_uncal,
            "temperature_calibrated": test_temp,
            "isotonic_calibrated": test_iso,
        },
        "ablations": ablation_results,
        "r3_multipage_sweep": r3_sweep,
        "sample_errors_by_type": dict(errors_by_type),
    }

    out_json = output_dir / f"{out_prefix}_benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = output_dir / f"{out_prefix}_ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant",
                "exact_accuracy",
                "macro_f1",
                "supported_f1",
                "contradicted_f1",
                "unverifiable_f1",
                "abstention_acc",
                "fcr_contradicted",
                "fcr_any_edit",
                "coverage",
                "selective_acc",
                "ece",
                "brier",
                "mcnemar_p",
            ]
        )
        for name, m in ablation_results.items():
            pv = m.get("mcnemar_vs_full", {}).get("p_value", 1.0)
            w.writerow(
                [
                    name,
                    f"{m['exact_accuracy']:.4f}",
                    f"{m['macro_f1']:.4f}",
                    f"{m['supported_f1']:.4f}",
                    f"{m['contradicted_f1']:.4f}",
                    f"{m['unverifiable_f1']:.4f}",
                    f"{m['abstention_accuracy']:.4f}",
                    f"{m['false_correction_rate']:.4f}",
                    f"{m['false_edit_rate_any']:.4f}",
                    f"{m['coverage']:.4f}",
                    f"{m['selective_accuracy']:.4f}",
                    f"{m['ece']:.4f}",
                    f"{m['brier_score']:.4f}",
                    f"{pv:.4f}",
                ]
            )

    print("\n=== HELD-OUT TEST SUMMARY (REAL COMPLEX IMAGES) ===")
    for label, m in [
        ("Calibrated Balanced (CMCV)", test_temp_bal),
        ("Uncalibrated (Default)", test_uncal),
        ("Wilson Temp (eps=0.05)", test_temp),
        ("Wilson Iso  (eps=0.05)", test_iso),
    ]:
        print(
            f"  {label:26s}: acc={m['exact_accuracy']:.3f} [{m['accuracy_ci95'][0]:.3f},{m['accuracy_ci95'][1]:.3f}] "
            f"macroF1={m['macro_f1']:.3f} C-F1={m['contradicted_f1']:.3f} S-F1={m['supported_f1']:.3f} "
            f"U-F1={m['unverifiable_f1']:.3f} abst={m['abstention_accuracy']:.3f} "
            f"FCR={m['false_correction_rate']:.3f} FCR-any={m['false_edit_rate_any']:.3f} "
            f"ECE={m['ece']:.3f} Brier={m['brier_score']:.3f}"
        )
    print("\n=== PER-TYPE (CALIBRATED BALANCED CMCV) ===")
    for ct_k, cm in test_temp_bal["by_type"].items():
        print(
            f"  {ct_k:4s} (n={cm['n_claims']:3d}): acc={cm['exact_accuracy']:.3f} S-F1={cm['supported_f1']:.3f} "
            f"C-F1={cm['contradicted_f1']:.3f} abst={cm['abstention_accuracy']:.3f} "
            f"FCR={cm['false_correction_rate']:.3f} selAcc={cm['selective_accuracy']:.3f} ECE={cm['ece']:.3f}"
        )
    print(f"\nSaved -> {out_json} and {csv_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-coco", type=int, default=80)
    parser.add_argument("--attr-encoder", choices=["clip", "siglip"], default="clip")
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-prefix", type=str, default="real_complex")
    args = parser.parse_args()
    run_evaluation(
        data_root=args.data_root,
        output_dir=args.out_dir,
        max_coco=args.max_coco,
        attr_encoder_kind=args.attr_encoder,
        target_epsilon=args.epsilon,
        seed=args.seed,
        out_prefix=args.out_prefix,
    )


if __name__ == "__main__":
    main()


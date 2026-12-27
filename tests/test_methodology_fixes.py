"""Regression tests for research-paper methodology fixes across Stages 1-4."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFilter

from cmcv.aggregator import EvidenceAggregator
from cmcv.calibration import PerTypeCalibrator, compute_brier, fit_attribute_kappa
from cmcv.decomposer import (
    RuleBasedDecomposer,
    canonicalize_attribute,
    get_attribute_alternatives,
)
from cmcv.schemas import (
    AtomicClaim,
    BoundingBox,
    CauseTag,
    ClaimType,
    OCRToken,
    PageEvidence,
    Verdict,
)
from cmcv.verifiers.attribute_verifier import AttributeVerifier
from cmcv.verifiers.count_verifier import CountVerifier, deduplicate_pages
from cmcv.verifiers.object_verifier import ObjectVerifier, estimate_class_negative_reliability
from cmcv.verifiers.ocr_verifier import (
    OCRVerifier,
    claimed_precision_tolerance,
    within_numeric_tolerance,
)
from cmcv.verifiers.spatial_verifier import SpatialVerifier


class _FakeDet:
    def __init__(self, map_fn):
        self.map_fn = map_fn
        self.calls: list[str] = []

    def detect(self, page: PageEvidence, entity_query: str) -> list[BoundingBox]:
        self.calls.append(entity_query)
        return self.map_fn(page, entity_query)


class _FakeEnc:
    """Encoder simulating realistic CLIP cosine similarities (small margins)."""

    def __init__(self, sims: dict[str, float]) -> None:
        self.sims = sims
        self.kappa_multiplier = 999.0  # Must be IGNORED (no hidden Eq. 4 hacks!)
        self.use_gate_only_grounding = True  # Must be IGNORED!

    def score_attributes(self, image, bbox, candidates, entity=""):
        return {c: self.sims.get(c, 0.10) for c in candidates}


def _sharp_page(page_idx: int = 1, color: tuple[int, int, int] = (20, 40, 200)) -> PageEvidence:
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, 251, 251), outline=(30, 30, 30), width=3)
    draw.rectangle((50, 50, 120, 140), fill=color)
    return PageEvidence(page_id=f"p{page_idx}", page_idx=page_idx, image=img)


def test_color_canonicalization_and_hair_vs_general_groups() -> None:
    assert canonicalize_attribute("grey") == "gray"
    assert canonicalize_attribute("blond") == "blonde"
    assert "cyan" in get_attribute_alternatives("red")
    assert "navy" in get_attribute_alternatives("red")
    assert "blonde" not in get_attribute_alternatives("red", entity="car")
    assert "blonde" in get_attribute_alternatives("brown", entity="hair")


def test_decomposer_intro_scope_propagates_cited_pages_and_paper_example() -> None:
    dec = RuleBasedDecomposer()
    # Intro scope propagation
    claims = dec.decompose("On page 2, the 2023 value is 4.5, and the legend is at the left of the plot.")
    assert len(claims) >= 2
    for c in claims:
        assert c.page_scope == [2]
        assert c.cited_pages == [2]

    # Paper Section 4.1 example: "the chart on page 2 shows three blue bars left of the legend"
    ex = dec.decompose("The chart on page 2 shows three blue bars left of the legend.")
    ctypes = {c.claim_type for c in ex}
    assert ClaimType.CNT in ctypes
    assert ClaimType.ATTR in ctypes
    assert ClaimType.SPA in ctypes
    assert all(c.page_scope == [2] for c in ex)

    # Object-centered frame explicitly flagged
    obj_frame = dec.decompose("The bag is to his left.")
    assert any(c.metadata.get("object_centered_frame") for c in obj_frame)


def test_attribute_verifier_strict_eq4_no_confirmation_bias() -> None:
    det = _FakeDet(lambda p, q: [BoundingBox(x1=0.2, y1=0.2, x2=0.6, y2=0.6, confidence=0.80)] if q == "dress" else [])
    enc = _FakeEnc({"red": 0.25, "blue": 0.20})
    ver = AttributeVerifier(object_verifier=ObjectVerifier(detector=det), encoder=enc, kappa=10.0)
    claim = AtomicClaim(
        claim_id="a1",
        text="dress is red",
        quote="red",
        claim_type=ClaimType.ATTR,
        span=(0, 3),
        target_entity="dress",
        attribute="red",
        attribute_alternatives=["blue"],
    )
    ev = ver.verify_page(claim, _sharp_page(1))
    # Exact Eq. 4 check: s_hat = exp(10*0.25) / (exp(10*0.25) + exp(10*0.20)), sigma+ = g * s_hat
    expected_s_hat = math.exp(2.5) / (math.exp(2.5) + math.exp(2.0))
    assert math.isclose(ev.sigma_plus, 0.80 * expected_s_hat, abs_tol=1e-6)
    assert math.isclose(ev.sigma_minus, 0.80 * (1.0 - expected_s_hat), abs_tol=1e-6)

    # Missing bare entity must NOT query "red dress" (prevents confirmation bias)
    det_empty = _FakeDet(lambda p, q: [BoundingBox(x1=0.1, y1=0.1, x2=0.3, y2=0.3, confidence=0.9)] if q == "red dress" else [])
    ver2 = AttributeVerifier(object_verifier=ObjectVerifier(detector=det_empty), encoder=enc)
    ev2 = ver2.verify_page(claim, _sharp_page(1))
    assert (ev2.sigma_plus, ev2.sigma_minus) == (0.0, 0.0)
    assert det_empty.calls == ["dress"]


def test_count_verifier_quality_guard_and_unscoped_multipage_no_false_conflict() -> None:
    def _det(page: PageEvidence, q: str) -> list[BoundingBox]:
        if page.page_idx == 1:
            return [BoundingBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2, confidence=0.95)]
        return [
            BoundingBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2, confidence=0.95),
            BoundingBox(x1=0.5, y1=0.5, x2=0.6, y2=0.6, confidence=0.95),
        ]

    cnt = CountVerifier(object_verifier=ObjectVerifier(detector=_FakeDet(_det)))
    claim = AtomicClaim(
        claim_id="c1",
        text="2 bar",
        quote="2",
        claim_type=ClaimType.CNT,
        span=(0, 1),
        target_entity="bar",
        expected_count=2,
        page_scope=None,
    )
    evs = cnt.verify_pages(claim, [_sharp_page(1), _sharp_page(2)])
    # Page 1 has 1 bar, page 2 has 2 bars -> unscoped multi-page must NOT refute from distractor page 1
    assert evs[0].sigma_minus == 0.0
    assert evs[1].sigma_plus > 0.90

    # Two pre-NMS duplicates of 1 object must NOT trigger crowding refusal
    dup_det = _FakeDet(
        lambda p, q: [
            BoundingBox(x1=0.2, y1=0.2, x2=0.5, y2=0.5, confidence=0.90),
            BoundingBox(x1=0.21, y1=0.21, x2=0.51, y2=0.51, confidence=0.80),
        ]
    )
    cnt_dup = CountVerifier(object_verifier=ObjectVerifier(detector=dup_det))
    ev_dup = cnt_dup.verify_page(claim.model_copy(update={"expected_count": 1, "page_scope": [1]}), _sharp_page(1))
    assert ev_dup.cause_tag != CauseTag.CROWDED_OR_OUT_OF_RANGE
    assert ev_dup.sigma_plus > 0.85

    # Degraded page returns (0, 0) QUALITY_DEGRADED
    deg_img = _sharp_page(1).load_image().resize((80, 80)).filter(ImageFilter.GaussianBlur(radius=3.0))
    ev_deg = cnt_dup.verify_page(claim.model_copy(update={"page_scope": [1]}), PageEvidence(page_id="d", page_idx=1, image=deg_img))
    assert (ev_deg.sigma_plus, ev_deg.sigma_minus) == (0.0, 0.0)
    assert ev_deg.cause_tag == CauseTag.QUALITY_DEGRADED


def test_dedup_white_pages_not_collapsed() -> None:
    # Two completely distinct white-background documents with text/boxes in different places
    img1 = Image.new("RGB", (240, 240), (255, 255, 255))
    d1 = ImageDraw.Draw(img1)
    d1.rectangle((20, 20, 90, 90), fill=(10, 10, 10))
    d1.rectangle((140, 160, 210, 210), fill=(200, 30, 30))

    img2 = Image.new("RGB", (240, 240), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    d2.rectangle((150, 20, 220, 80), fill=(20, 160, 40))
    d2.ellipse((20, 140, 110, 220), fill=(30, 60, 210))

    kept = deduplicate_pages(
        [PageEvidence(page_id="a", page_idx=1, image=img1), PageEvidence(page_id="b", page_idx=2, image=img2)]
    )
    assert len(kept) == 2


def test_ocr_precision_tolerance_and_multiword_anchor() -> None:
    assert math.isclose(claimed_precision_tolerance("4.5"), 0.05)
    assert math.isclose(claimed_precision_tolerance("4.50"), 0.005)
    assert math.isclose(claimed_precision_tolerance("12.5M"), 50_000.0)
    assert within_numeric_tolerance(4.53, 4.5, is_approximate=False, claimed_text="4.5")
    assert not within_numeric_tolerance(4.58, 4.5, is_approximate=False, claimed_text="4.5")
    assert not within_numeric_tolerance(1002, 1000, is_approximate=False, claimed_text="1000")

    class _MultiTokOCR:
        def recognize(self, page):
            return [
                OCRToken(text="Net", confidence=0.95, bbox=BoundingBox(x1=0.05, y1=0.2, x2=0.12, y2=0.25)),
                OCRToken(text="Profit", confidence=0.95, bbox=BoundingBox(x1=0.13, y1=0.2, x2=0.24, y2=0.25)),
                OCRToken(text="$3.2M", confidence=0.95, bbox=BoundingBox(x1=0.40, y1=0.2, x2=0.52, y2=0.25)),
            ]

    ocr = OCRVerifier(ocr_backend=_MultiTokOCR())
    claim = AtomicClaim(
        claim_id="o1",
        text="Net Profit: $3.2M",
        quote="Net Profit is $3.2M",
        claim_type=ClaimType.OCR,
        span=(0, 19),
        ocr_anchor="Net Profit",
        ocr_value="$3.2M",
    )
    ev = ocr.verify_page(claim, _sharp_page(1))
    assert ev.sigma_plus > 0.90
    assert ev.sigma_minus == 0.0


def test_spatial_object_frame_and_multi_instance_ambiguity() -> None:
    def _det(page: PageEvidence, q: str):
        if q == "cat":
            return [
                BoundingBox(x1=0.1, y1=0.4, x2=0.2, y2=0.6, confidence=0.90),
                BoundingBox(x1=0.7, y1=0.4, x2=0.8, y2=0.6, confidence=0.88),
            ]
        if q == "dog":
            return [BoundingBox(x1=0.4, y1=0.4, x2=0.5, y2=0.6, confidence=0.92)]
        return []

    spa = SpatialVerifier(object_verifier=ObjectVerifier(detector=_FakeDet(_det)))
    amb = AtomicClaim(
        claim_id="s1",
        text="cat is left-of dog",
        quote="cat is left of dog",
        claim_type=ClaimType.SPA,
        span=(0, 18),
        target_entity="cat",
        secondary_entity="dog",
        relation="left-of",
    )
    ev = spa.verify_page(amb, _sharp_page(1))
    assert (ev.sigma_plus, ev.sigma_minus) == (0.0, 0.0)
    assert ev.cause_tag == CauseTag.AMBIGUOUS_GEOMETRY

    obj_frame = amb.model_copy(update={"metadata": {"object_centered_frame": True}})
    ev_of = spa.verify_page(obj_frame, _sharp_page(1))
    assert (ev_of.sigma_plus, ev_of.sigma_minus) == (0.0, 0.0)
    assert ev_of.cause_tag == CauseTag.AMBIGUOUS_GEOMETRY


def test_calibrator_serialization_kappa_and_rho_helpers() -> None:
    # Unjudgeable (0, 0) rows must not wreck temperature scaling
    raw_p = [0.0, 0.0, 0.2, 0.3, 0.7, 0.85, 0.92, 0.97]
    raw_m = [0.0, 0.0, 0.8, 0.7, 0.3, 0.15, 0.08, 0.03]
    pl = [0, 0, 0, 0, 1, 1, 1, 1]
    nl = [0, 0, 1, 1, 0, 0, 0, 0]

    cal = PerTypeCalibrator(method="temperature")
    stats = cal.fit_type(ClaimType.OBJ, raw_p, pl, raw_m, nl, scope_sizes=[1] * 8)
    assert stats["n_fit_pos"] == 6.0
    assert math.isclose(compute_brier([0.9, 0.1], [1, 0]), 0.01, abs_tol=1e-12)

    kappa = fit_attribute_kappa(
        [{"red": 0.30, "blue": 0.22}, {"red": 0.20, "blue": 0.28}] * 5,
        ["red", "red"] * 5,
        [["blue"], ["blue"]] * 5,
        [1, 0] * 5,
    )
    assert kappa > 5.0
    cal.fitted_kappa = kappa
    restored = PerTypeCalibrator.from_dict(cal.to_dict())
    assert math.isclose(restored.fitted_kappa or 0.0, kappa, abs_tol=1e-9)

    assert math.isclose(estimate_class_negative_reliability([True, False, True], [True, True, True]), 2.0 / 3.0)

    agg = EvidenceAggregator(calibrator=restored)
    assert agg.aggregate(
        AtomicClaim(claim_id="x", text="x", quote="x", claim_type=ClaimType.OBJ, span=(0, 1)),
        [],
    ).verdict == Verdict.UNVERIFIABLE


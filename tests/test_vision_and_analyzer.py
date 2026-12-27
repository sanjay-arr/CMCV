"""Tests for natural attribute decomposition, backend resolution, and image analyzer helpers."""

from PIL import Image

from cmcv.analyzer import DetectedObjectInfo, extract_question_entities, render_annotated_image
from cmcv.decomposer import RuleBasedDecomposer, get_attribute_alternatives
from cmcv.pipeline import resolve_verifier_backend
from cmcv.schemas import BoundingBox, ClaimType
from cmcv.verifiers.count_verifier import poisson_binomial_pmf
from cmcv.verifiers.object_verifier import calibrate_gdino_confidence


def test_expanded_attribute_mutex_groups() -> None:
    assert "brown" in get_attribute_alternatives("black")
    assert "long" in get_attribute_alternatives("short")
    assert "metal" in get_attribute_alternatives("wooden")
    assert "sad" in get_attribute_alternatives("smiling")
    assert "closed" in get_attribute_alternatives("open")
    assert "sitting" in get_attribute_alternatives("standing")

    dec = RuleBasedDecomposer()
    c_hair = dec.decompose("The girl has black hair colour.")
    assert len(c_hair) == 1
    assert c_hair[0].target_entity == "hair"
    assert c_hair[0].attribute == "black"
    assert "brown" in c_hair[0].attribute_alternatives


def test_gdino_confidence_calibration_count_idempotence() -> None:
    # Weak borderline raw detections stay low
    assert calibrate_gdino_confidence(0.30) < 0.30
    assert calibrate_gdino_confidence(0.35) < 0.40
    # Two strong cartoon/photo detections (0.67, 0.665) calibrate so P(N=2) >= 0.55 (Supported)
    p1 = calibrate_gdino_confidence(0.67)
    p2 = calibrate_gdino_confidence(0.665)
    pmf = poisson_binomial_pmf([p1, p2])
    assert pmf[2] >= 0.55
    assert int(pmf.argmax()) == 2


def test_decomposer_natural_color_phrases() -> None:
    dec = RuleBasedDecomposer()
    c1 = dec.decompose("The colour of the women is green.")
    assert len(c1) == 1
    assert c1[0].claim_type == ClaimType.ATTR
    assert c1[0].target_entity == "women"
    assert c1[0].attribute == "green"

    c2 = dec.decompose("The woman's dress is blue.")
    assert len(c2) == 1
    assert c2[0].target_entity == "dress"
    assert c2[0].attribute == "blue"

    c3 = dec.decompose("The woman is wearing a green dress.")
    assert len(c3) == 1
    assert c3[0].target_entity == "dress"
    assert c3[0].attribute == "green"


def test_backend_resolution_and_analyzer_helpers() -> None:
    assert resolve_verifier_backend("cpu") == "cpu"
    assert resolve_verifier_backend("vision") == "vision"
    assert resolve_verifier_backend("auto") in {"vision", "cpu"}

    ents = extract_question_entities("How many eyes does the creature have?")
    assert "eyes" in ents
    assert "creature" in ents

    img = Image.new("RGB", (128, 128), (255, 255, 255))
    annotated = render_annotated_image(
        img,
        [
            DetectedObjectInfo(
                label="dress",
                confidence=0.91,
                bbox=BoundingBox(x1=0.2, y1=0.2, x2=0.8, y2=0.8),
                dominant_color="blue",
                color_confidence=0.88,
            )
        ],
    )
    assert annotated.size == (128, 128)

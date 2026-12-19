"""Tests for natural attribute decomposition, backend resolution, and image analyzer helpers."""

from PIL import Image

from cmcv.analyzer import DetectedObjectInfo, extract_question_entities, render_annotated_image
from cmcv.decomposer import RuleBasedDecomposer
from cmcv.pipeline import resolve_verifier_backend
from cmcv.schemas import BoundingBox, ClaimType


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

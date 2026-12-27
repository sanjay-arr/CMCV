"""Stage 2 Object Verifier (obj) with class-wise negative reliability & page-scope rule."""

from __future__ import annotations

import inspect
import math
from typing import Any

from cmcv.cache import PageCache, compute_image_hash
from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, PageEvidence, VerifierEvidence
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.cpu_backends import CPUObjectDetector, assess_page_quality

_GDINO_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}

_CHART_PRIMITIVE_TOKENS = {
    "legend",
    "plot",
    "chart",
    "graph",
    "axis",
    "axes",
    "dashed",
    "trend",
}

_GEOMETRIC_SHAPE_TOKENS = {
    "bar",
    "circle",
    "square",
    "rectangle",
    "triangle",
    "box",
    "block",
}


def _resolve_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def estimate_class_negative_reliability(
    detected_flags: list[bool],
    gold_present: list[bool],
    default_rho: float = 0.85,
) -> float:
    """Estimate rho_ij as class-wise recall at the detector operating point on calibration data."""
    pos_total = sum(1 for g in gold_present if g)
    if pos_total == 0:
        return default_rho
    tp = sum(1 for d, g in zip(detected_flags, gold_present, strict=True) if d and g)
    return float(max(0.0, min(1.0, tp / pos_total)))


def calibrate_gdino_confidence(
    raw_score: float,
    midpoint: float = 0.42,
    slope: float = 10.0,
) -> float:
    """Map raw GroundingDINO scores to calibrated Bernoulli presence probabilities for Eq. 2 DP."""
    z = slope * (float(raw_score) - midpoint)
    return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))


class GroundingDINODetector:
    """Open-vocabulary Grounding DINO detector (supports CPU and CUDA via `cmcv[gpu]`)."""

    version = "grounding-dino-v2"

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = "auto",
        default_threshold: float = 0.28,
        calibrate_scores: bool = False,
    ) -> None:
        self.device = _resolve_device(device)
        if model_name is None or model_name == "auto":
            self.model_name = (
                "IDEA-Research/grounding-dino-base"
                if self.device == "cuda"
                else "IDEA-Research/grounding-dino-tiny"
            )
        else:
            self.model_name = model_name
        self.default_threshold = default_threshold
        self.calibrate_scores = calibrate_scores
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        cache_key = (self.model_name, self.device)
        if cache_key in _GDINO_CACHE:
            self._processor, self._model = _GDINO_CACHE[cache_key]
            return
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:  # pragma: no cover - optional GPU/vision path
            raise ImportError(
                "GroundingDINODetector requires `transformers` and `torch`. Install with `pip install -e '.[gpu]'`."
            ) from exc
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_name, local_files_only=True)
            self._model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_name, local_files_only=True
                )
                .to(self.device)
                .eval()
            )
        except OSError:
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name)
                .to(self.device)
                .eval()
            )
        _GDINO_CACHE[cache_key] = (self._processor, self._model)

    def _post_process(
        self,
        outputs: Any,
        input_ids: Any,
        threshold: float,
        target_size: tuple[int, int],
    ) -> dict[str, Any]:
        fn = self._processor.post_process_grounded_object_detection
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {
            "outputs": outputs,
            "input_ids": input_ids,
            "text_threshold": threshold,
            "target_sizes": [target_size],
        }
        if "threshold" in sig.parameters:
            kwargs["threshold"] = threshold
        else:
            kwargs["box_threshold"] = threshold
        return fn(**kwargs)[0]

    def detect_prompt(
        self,
        page: PageEvidence,
        prompt: str,
        box_threshold: float | None = None,
    ) -> list[BoundingBox]:
        """Run GroundingDINO with an arbitrary dot-separated prompt (e.g. 'eye. hand. apple.')."""
        self._ensure_loaded()
        import torch

        thresh = float(self.default_threshold if box_threshold is None else box_threshold)
        image = page.load_image()
        w, h = image.size
        text = prompt.strip().lower()
        if not text:
            return []
        if not text.endswith("."):
            text += "."
        inputs = self._processor(images=image, text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        results = self._post_process(outputs, inputs.input_ids, thresh, (h, w))
        scores = results.get("scores", [])
        raw_boxes = results.get("boxes", [])
        if len(scores) == 0 or len(raw_boxes) == 0:
            return []
        labels = list(results.get("text_labels") or results.get("labels") or [])
        if len(labels) < len(scores):
            labels.extend([""] * (len(scores) - len(labels)))
        boxes: list[BoundingBox] = []
        for score, box, label in zip(scores, raw_boxes, labels, strict=False):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            conf = calibrate_gdino_confidence(float(score)) if self.calibrate_scores else float(score)
            boxes.append(
                BoundingBox(
                    x1=max(0.0, min(1.0, x1 / w)),
                    y1=max(0.0, min(1.0, y1 / h)),
                    x2=max(0.0, min(1.0, x2 / w)),
                    y2=max(0.0, min(1.0, y2 / h)),
                    label=str(label).strip(),
                    confidence=conf,
                    page_idx=page.page_idx,
                )
            )
        return boxes

    def detect(
        self,
        page: PageEvidence,
        entity_query: str,
        box_threshold: float | None = None,
    ) -> list[BoundingBox]:
        q = entity_query.strip().lower()
        if not q:
            return []
        boxes = self.detect_prompt(page, q, box_threshold=box_threshold)
        # Try singular form if plural phrasing yielded nothing (e.g. "women" -> "woman", "eyes" -> "eye")
        if not boxes and q.endswith("s") and len(q) > 3:
            singular = {"women": "woman", "men": "man", "children": "child", "people": "person"}.get(
                q, q[:-1]
            )
            boxes = self.detect_prompt(page, singular, box_threshold=box_threshold)
        return boxes


class HybridObjectDetector:
    """Routes chart/synthetic primitives to CPUObjectDetector and semantic objects to GroundingDINO."""

    version = "hybrid-gdino-cpu-v2"

    def __init__(
        self,
        gdino_detector: GroundingDINODetector | None = None,
        cpu_detector: CPUObjectDetector | None = None,
    ) -> None:
        self.gdino = gdino_detector or GroundingDINODetector()
        self.cpu = cpu_detector or CPUObjectDetector()

    def detect(self, page: PageEvidence, entity_query: str) -> list[BoundingBox]:
        if page.metadata.get("gt_detections") or page.metadata.get("detections"):
            return self.cpu.detect(page, entity_query)

        tokens = set(entity_query.lower().split())
        is_synthetic = page.metadata.get("scene_type") == "synthetic"
        if is_synthetic:
            return self.cpu.detect(page, entity_query)

        # Route thin dashed trend lines on chart images to CPU fallback only if GroundingDINO misses
        gdino_boxes = self.gdino.detect(page, entity_query)
        if gdino_boxes:
            ordered = sorted(gdino_boxes, key=lambda b: b.confidence, reverse=True)
            kept: list[BoundingBox] = []
            for cand in ordered:
                if any(cand.iou(k) > 0.50 or cand.ioa(k) >= 0.70 or k.ioa(cand) >= 0.70 for k in kept):
                    continue
                kept.append(cand)
            return kept
        if tokens & {"dashed", "trend"}:
            return self.cpu.detect(page, entity_query)
        return []


class ObjectVerifier(BaseVerifier):
    """Verifies object existence claims (tau = obj) returning (sigma+, sigma-)."""

    version = "obj-verifier-v1"

    def __init__(
        self,
        detector: Any | None = None,
        cache: PageCache | None = None,
        box_threshold: float = 0.30,
        default_neg_reliability: float = 0.85,
        class_neg_reliability: dict[str, float] | None = None,
        min_resolution_px: int = 128,
        blur_laplacian_threshold: float = 25.0,
        quality_degrade_factor: float = 0.0,
    ) -> None:
        self.detector = detector or CPUObjectDetector()
        self.cache = cache
        self.box_threshold = box_threshold
        self.default_neg_reliability = default_neg_reliability
        self.class_neg_reliability = class_neg_reliability or {}
        self.min_resolution_px = min_resolution_px
        self.blur_laplacian_threshold = blur_laplacian_threshold
        self.quality_degrade_factor = max(0.0, min(1.0, quality_degrade_factor))

    def detect_entity(self, page: PageEvidence, entity: str) -> list[BoundingBox]:
        """Detect boxes for `entity`, consulting index-time PageCache first.

        Thresholds raw detector scores directly inside the detector (when supported) so
        downstream calibration never causes double-thresholding drop-outs.
        """
        img = page.load_image()
        page_hash = compute_image_hash(img)
        det_ver = getattr(self.detector, "version", "det")
        cache_entity = f"{det_ver}:t{self.box_threshold:.3f}:{entity}"
        if self.cache is not None and not page.metadata.get("gt_detections"):
            cached = self.cache.get_boxes(page_hash, cache_entity)
            if cached is not None:
                return [b.model_copy(update={"page_idx": page.page_idx}) for b in cached]

        det_sig = inspect.signature(self.detector.detect)
        if "box_threshold" in det_sig.parameters:
            boxes = self.detector.detect(page, entity, box_threshold=self.box_threshold)
        else:
            boxes = self.detector.detect(page, entity)
        # Only re-filter when detector returns raw (uncalibrated) scores
        if getattr(self.detector, "calibrate_scores", False):
            filtered = list(boxes)
        else:
            filtered = [b for b in boxes if b.confidence >= self.box_threshold]
        if self.cache is not None and not page.metadata.get("gt_detections"):
            self.cache.put_boxes(page_hash, cache_entity, filtered)
        return filtered

    def _effective_rho(self, entity: str, page: PageEvidence, quality: dict[str, Any]) -> float:
        base_rho = float(
            self.class_neg_reliability.get(entity.lower().strip(), self.default_neg_reliability)
        )
        # Quality degradation reduces absence-based refutation reliability (default 0.0 per config)
        if quality.get("is_degraded", False) or page.quality_flags.get("degraded", False):
            return max(0.0, min(1.0, base_rho * self.quality_degrade_factor))
        return max(0.0, min(1.0, base_rho))

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        entity = (claim.target_entity or claim.text).strip()
        if not entity:
            return self.unjudgeable(page.page_idx, CauseTag.UNJUDGEABLE, self.version)

        img = page.load_image()
        quality = assess_page_quality(
            img,
            min_resolution_px=self.min_resolution_px,
            blur_threshold=self.blur_laplacian_threshold,
        )
        is_degraded = bool(quality["is_degraded"] or page.quality_flags.get("degraded", False))
        boxes = self.detect_entity(page, entity)

        if boxes:
            best_box = max(boxes, key=lambda b: b.confidence)
            sigma_plus = float(max(0.0, min(1.0, best_box.confidence)))
            if is_degraded:
                sigma_plus *= float(quality["quality_factor"])
            rho = self._effective_rho(entity, page, quality)
            # Absence-based refutation permitted ONLY if page-scoped and not degraded
            if claim.page_scope is not None and not is_degraded:
                sigma_minus = float(max(0.0, min(1.0, rho * (1.0 - sigma_plus))))
            else:
                sigma_minus = 0.0
            return VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=sigma_plus,
                sigma_minus=sigma_minus,
                raw_sigma_plus=sigma_plus,
                raw_sigma_minus=sigma_minus,
                bbox=best_box,
                cause_tag=CauseTag.NONE if sigma_plus >= 0.5 else CauseTag.LOW_RELIABILITY,
                verifier_version=self.version,
                details={"num_boxes": len(boxes), "quality": quality},
            )

        # No boxes found
        if is_degraded:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.QUALITY_DEGRADED,
                self.version,
                details={"quality": quality},
            )
        if claim.page_scope is None:
            # Unscoped claims cannot be refuted from single-page absence
            return self.unjudgeable(
                page.page_idx,
                CauseTag.UNSCOPED_ABSENCE,
                self.version,
                details={"quality": quality},
            )

        rho = self._effective_rho(entity, page, quality)
        sigma_minus = float(max(0.0, min(1.0, rho)))
        return VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=0.0,
            sigma_minus=sigma_minus,
            raw_sigma_plus=0.0,
            raw_sigma_minus=sigma_minus,
            cause_tag=CauseTag.NOT_FOUND,
            verifier_version=self.version,
            details={"num_boxes": 0, "rho": rho, "quality": quality},
        )

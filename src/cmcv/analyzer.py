"""Full-picture image classification, open-vocabulary detection, OCR, and grounded analysis."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from cmcv.schemas import BoundingBox, OCRToken, PageEvidence
from cmcv.verifiers.attribute_verifier import CLIPAttributeEncoder
from cmcv.verifiers.count_verifier import nms_boxes
from cmcv.verifiers.cpu_backends import assess_page_quality, load_ocr_backend
from cmcv.verifiers.object_verifier import GroundingDINODetector, _resolve_device

logger = logging.getLogger(__name__)
_BLIP_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


class BLIPVQAModel:
    """Open-ended local Vision Question-Answering model (`Salesforce/blip-vqa-base`)."""

    version = "blip-vqa-base-v1"

    def __init__(
        self,
        model_name: str = "Salesforce/blip-vqa-base",
        device: str | None = "auto",
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        cache_key = (self.model_name, self.device)
        if cache_key in _BLIP_CACHE:
            self._processor, self._model = _BLIP_CACHE[cache_key]
            return
        from transformers import BlipForQuestionAnswering, BlipProcessor

        try:
            proc = BlipProcessor.from_pretrained(self.model_name, local_files_only=True)
            model = BlipForQuestionAnswering.from_pretrained(
                self.model_name, local_files_only=True
            ).to(self.device).eval()
        except Exception:
            proc = BlipProcessor.from_pretrained(self.model_name)
            model = BlipForQuestionAnswering.from_pretrained(self.model_name).to(self.device).eval()
        _BLIP_CACHE[cache_key] = (proc, model)
        self._processor, self._model = proc, model

    def answer(self, image: Image.Image, question: str, max_new_tokens: int = 24) -> str:
        """Answer an arbitrary natural-language question about `image`."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(image.convert("RGB"), question.strip(), return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        return str(self._processor.decode(out_ids[0], skip_special_tokens=True)).strip()

DEFAULT_SCENE_LABELS: list[str] = [
    "photograph of a person",
    "fashion or clothing photograph",
    "cartoon or digital illustration",
    "bar chart or data plot",
    "document or data table",
    "software screenshot or user interface",
    "diagram or flowchart",
    "outdoor nature scene",
    "indoor room scene",
    "product photograph",
    "animal photograph",
]

DEFAULT_DETECTION_GROUPS: list[list[str]] = [
    ["person", "woman", "man", "face", "eye", "hand", "dress", "shirt", "shoe", "animal", "dog", "cat", "bird"],
    ["apple", "arrow", "car", "tree", "building", "table", "chart", "bar", "phone", "laptop", "book", "bag", "flower"],
]

ANALYZER_COLORS: list[str] = [
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "black",
    "white",
    "gray",
    "brown",
    "pink",
]

_QUESTION_STOPWORDS = {
    "what",
    "which",
    "who",
    "where",
    "when",
    "why",
    "how",
    "many",
    "much",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "with",
    "color",
    "colour",
    "this",
    "that",
    "these",
    "those",
    "picture",
    "image",
    "photo",
    "page",
    "there",
    "has",
    "have",
    "shown",
    "visible",
    "can",
    "you",
    "tell",
    "me",
    "check",
    "about",
}


class DetectedObjectInfo(BaseModel):
    """One detected visual object with bounding box and dominant CLIP color."""

    label: str
    confidence: float
    bbox: BoundingBox
    dominant_color: str = ""
    color_confidence: float = 0.0


class ImageAnalysisReport(BaseModel):
    """Structured full-image classification, detection, OCR, and Q&A report."""

    image_path: str | None = None
    width: int
    height: int
    quality: dict[str, Any] = Field(default_factory=dict)
    top_scene: str = ""
    scene_scores: dict[str, float] = Field(default_factory=dict)
    detections: list[DetectedObjectInfo] = Field(default_factory=list)
    object_counts: dict[str, int] = Field(default_factory=dict)
    ocr_tokens: list[OCRToken] = Field(default_factory=list)
    ocr_text: str = ""
    summary: str = ""
    question: str | None = None
    answer: str | None = None


def extract_question_entities(question: str | None) -> list[str]:
    """Extract likely target object nouns from a user question."""
    if not question:
        return []
    tokens = re.findall(r"[a-zA-Z][a-zA-Z\-]{1,24}", question.lower())
    entities: list[str] = []
    for tok in tokens:
        if tok in _QUESTION_STOPWORDS:
            continue
        if tok not in entities:
            entities.append(tok)
    return entities


def render_annotated_image(
    image: Image.Image,
    detections: list[DetectedObjectInfo],
    ocr_tokens: list[OCRToken] | None = None,
) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of `image`."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    font = ImageFont.load_default()
    palette = [
        (37, 99, 235),
        (220, 38, 38),
        (5, 150, 105),
        (217, 119, 6),
        (124, 58, 237),
        (219, 39, 119),
    ]

    for idx, det in enumerate(detections):
        color = palette[idx % len(palette)]
        x1, y1, x2, y2 = det.bbox.to_pixels(w, h)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        tag = f"{det.label} ({det.confidence:.2f})"
        if det.dominant_color:
            tag += f" [{det.dominant_color}]"
        ty = max(0, y1 - 16)
        tx2 = min(w, x1 + max(80, len(tag) * 7 + 8))
        draw.rectangle((x1, ty, tx2, ty + 16), fill=color)
        draw.text((x1 + 4, ty + 2), tag, fill=(255, 255, 255), font=font)

    for tok in ocr_tokens or []:
        x1, y1, x2, y2 = tok.bbox.to_pixels(w, h)
        draw.rectangle((x1, y1, x2, y2), outline=(14, 165, 233), width=1)

    return canvas


class ImageAnalyzer:
    """End-to-end classifier, object/color detector, OCR reader, and Q&A helper."""

    def __init__(
        self,
        detector: GroundingDINODetector | None = None,
        clip_encoder: CLIPAttributeEncoder | None = None,
        ocr_backend: Any | None = None,
        vqa_model: BLIPVQAModel | None = None,
        box_threshold: float = 0.35,
    ) -> None:
        self.detector = detector or GroundingDINODetector(default_threshold=box_threshold)
        self.clip = clip_encoder or CLIPAttributeEncoder()
        self.ocr = ocr_backend or load_ocr_backend(prefer_rapid=True)
        self.vqa = vqa_model or BLIPVQAModel()
        self.box_threshold = box_threshold

    @staticmethod
    def _filter_same_label_nested(boxes: list[BoundingBox]) -> list[BoundingBox]:
        """Remove nested sub-part or spanning duplicate boxes for the same label."""
        ordered = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        kept: list[BoundingBox] = []
        for cand in ordered:
            if cand.area > 0.90 and cand.confidence < 0.50:
                continue
            if any(
                cand.iou(k) > 0.50 or cand.ioa(k) >= 0.70 or k.ioa(cand) >= 0.70
                for k in kept
            ):
                continue
            kept.append(cand)
        return kept

    def _detect_group(self, page: PageEvidence, labels: list[str]) -> list[BoundingBox]:
        if not labels:
            return []
        prompt = ". ".join(labels) + "."
        raw = self.detector.detect_prompt(page, prompt, box_threshold=self.box_threshold)
        # Keep per-label NMS so distinct objects do not suppress each other
        by_label: dict[str, list[BoundingBox]] = {}
        label_set = {lbl.strip().lower() for lbl in labels}
        for box in raw:
            lbl = box.label.strip().lower() or "object"
            # Normalize GroundingDINO subword fragments (e.g. "dres" -> "dress") back to prompt labels
            if lbl not in label_set:
                matched = next((cand for cand in label_set if cand.startswith(lbl) and len(lbl) >= 3), None)
                if matched:
                    lbl = matched
                    box = box.model_copy(update={"label": lbl})
            by_label.setdefault(lbl, []).append(box)
        kept: list[BoundingBox] = []
        for grp in by_label.values():
            kept.extend(nms_boxes(grp, iou_threshold=0.50))
        return kept

    def _answer_from_report(
        self,
        question: str,
        report: ImageAnalysisReport,
        q_entities: list[str],
    ) -> str:
        q_low = question.lower()
        # 1. Color question
        if "color" in q_low or "colour" in q_low:
            matches = [
                d
                for d in report.detections
                if not q_entities
                or any(e in d.label.lower() or d.label.lower() in e or e.rstrip("s") == d.label.lower() for e in q_entities)
            ]
            if matches:
                best = max(matches, key=lambda d: d.confidence)
                return f"The {best.label} is {best.dominant_color} (detection confidence {best.confidence:.2f}, color score {best.color_confidence:.2f})."

        # 2. Count question ("how many ...")
        if "how many" in q_low or "count" in q_low or "number of" in q_low:
            parts = []
            for ent in q_entities:
                singular = {"women": "woman", "men": "man", "children": "child", "people": "person"}.get(
                    ent, ent[:-1] if ent.endswith("s") and len(ent) > 3 else ent
                )
                cnt = report.object_counts.get(ent, report.object_counts.get(singular, 0))
                parts.append(f"{cnt} {ent}")
            if parts:
                return "Detected: " + ", ".join(parts) + "."

        # 3. Text / OCR question
        if any(k in q_low for k in ("text", "read", "say", "written", "value", "number", "price", "total")):
            if report.ocr_text:
                return f"Extracted text: {report.ocr_text}"
            return "No readable text was detected in the image."

        return report.summary

    def quick_answer(self, image_input: str | Path | Image.Image, question: str) -> str:
        """Fast targeted Q&A avoiding full-catalog scans unless needed."""
        img = image_input.convert("RGB") if isinstance(image_input, Image.Image) else Image.open(image_input).convert("RGB")
        page = PageEvidence(page_id="quick_page", page_idx=1, image=img)
        q_low = question.lower()
        q_entities = extract_question_entities(question)
        norm_q = [
            {"women": "woman", "men": "man", "children": "child", "people": "person"}.get(
                e, e[:-1] if e.endswith("s") and len(e) > 3 else e
            )
            for e in q_entities
        ]

        if ("color" in q_low or "colour" in q_low) and norm_q:
            boxes = self._filter_same_label_nested(self._detect_group(page, norm_q))
            if boxes:
                best = max(boxes, key=lambda b: b.confidence)
                sims = self.clip.score_attributes(img, best, ANALYZER_COLORS, entity=best.label)
                best_color = max(sims.items(), key=lambda kv: kv[1])[0]
                return f"The {best.label} is {best_color}."

        if ("how many" in q_low or "count" in q_low or "number of" in q_low) and norm_q:
            boxes = self._detect_group(page, norm_q)
            by_lbl: dict[str, list[BoundingBox]] = {}
            for b in boxes:
                by_lbl.setdefault(b.label.strip().lower() or norm_q[0], []).append(b)
            parts = []
            for raw_e, norm_e in zip(q_entities, norm_q, strict=True):
                cnt = len(self._filter_same_label_nested(by_lbl.get(norm_e, [])))
                parts.append(f"{cnt} {raw_e}")
            return "There are " + ", ".join(parts) + "."

        if any(k in q_low for k in ("text", "read", "say", "written", "value", "number", "price", "total")):
            tokens = self.ocr.recognize(page)
            txt = " | ".join(t.text for t in tokens if t.text.strip())
            return txt if txt else "No readable text was detected."

        # General open-ended question answering via BLIP-VQA
        try:
            ans = self.vqa.answer(img, question)
            if ans:
                return ans
        except Exception as exc:
            logger.warning("BLIP-VQA fallback triggered after error: %s", exc)

        rep, _ = self.analyze(img, question=question)
        return rep.answer or rep.summary

    def analyze(
        self,
        image_input: str | Path | Image.Image,
        question: str | None = None,
        custom_labels: list[str] | None = None,
        scene_labels: list[str] | None = None,
    ) -> tuple[ImageAnalysisReport, Image.Image]:
        """Classify scene, detect objects + colors, extract OCR text, and optionally answer `question`."""
        if isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
            img_path_str = None
        else:
            p = Path(image_input)
            img = Image.open(p).convert("RGB")
            img_path_str = str(p)

        page = PageEvidence(page_id="analysis_page", page_idx=1, image=img)
        quality = assess_page_quality(img)

        # 1. Zero-shot scene classification via CLIP
        scenes = scene_labels or DEFAULT_SCENE_LABELS
        scene_probs = self.clip.classify_image(img, scenes)
        sorted_scenes = dict(sorted(scene_probs.items(), key=lambda kv: -kv[1]))
        top_scene = next(iter(sorted_scenes), "")

        # 2. Object detection (custom labels, or general catalog + any unseen question entities)
        q_entities = extract_question_entities(question)
        raw_boxes: list[BoundingBox] = []
        if custom_labels:
            raw_boxes.extend(self._detect_group(page, [c.strip().lower() for c in custom_labels if c.strip()]))
        else:
            default_flat = {lbl for grp in DEFAULT_DETECTION_GROUPS for lbl in grp}
            if q_entities:
                norm_q = [
                    {"women": "woman", "men": "man", "children": "child", "people": "person"}.get(
                        e, e[:-1] if e.endswith("s") and len(e) > 3 else e
                    )
                    for e in q_entities
                ]
                extra_q = [e for e in norm_q if e not in default_flat]
                if extra_q:
                    raw_boxes.extend(self._detect_group(page, extra_q))
            for grp in DEFAULT_DETECTION_GROUPS:
                raw_boxes.extend(self._detect_group(page, grp))

        # Deduplicate overlapping/nested boxes per label
        dedup_by_label: dict[str, list[BoundingBox]] = {}
        for b in raw_boxes:
            lbl = b.label.strip().lower() or "object"
            dedup_by_label.setdefault(lbl, []).append(b)
        final_boxes: list[BoundingBox] = []
        for grp in dedup_by_label.values():
            final_boxes.extend(self._filter_same_label_nested(grp))
        final_boxes.sort(key=lambda b: b.confidence, reverse=True)

        # 3. Per-object dominant color via CLIP
        detections: list[DetectedObjectInfo] = []
        counts: dict[str, int] = {}
        for b in final_boxes[:25]:
            lbl = b.label.strip().lower() or "object"
            counts[lbl] = counts.get(lbl, 0) + 1
            sims = self.clip.score_attributes(img, b, ANALYZER_COLORS, entity=lbl)
            # Softmax with CLIP temperature 100
            best_color = max(sims.items(), key=lambda kv: kv[1])[0]
            # Compute probability margin for best color
            import numpy as np

            vals = np.array([100.0 * sims[c] for c in ANALYZER_COLORS], dtype=np.float64)
            vals -= np.max(vals)
            exps = np.exp(vals)
            probs = exps / np.sum(exps)
            color_conf = float(probs[ANALYZER_COLORS.index(best_color)])
            detections.append(
                DetectedObjectInfo(
                    label=lbl,
                    confidence=round(float(b.confidence), 4),
                    bbox=b,
                    dominant_color=best_color,
                    color_confidence=round(color_conf, 4),
                )
            )

        # 4. OCR extraction
        ocr_tokens = self.ocr.recognize(page)
        ocr_text = " | ".join(t.text for t in ocr_tokens if t.text.strip())

        # 5. Summary
        obj_summary = ", ".join(f"{cnt} {lbl}" for lbl, cnt in counts.items()) if counts else "no prominent objects"
        summary = f"Scene: {top_scene} ({sorted_scenes.get(top_scene, 0.0):.1%}). Detected: {obj_summary}."
        if ocr_text:
            summary += f" Text: {ocr_text[:200]}"

        report = ImageAnalysisReport(
            image_path=img_path_str,
            width=img.width,
            height=img.height,
            quality=quality,
            top_scene=top_scene,
            scene_scores={k: round(v, 4) for k, v in sorted_scenes.items()},
            detections=detections,
            object_counts=counts,
            ocr_tokens=ocr_tokens,
            ocr_text=ocr_text,
            summary=summary,
            question=question,
        )
        if question:
            ans = self._answer_from_report(question, report, q_entities)
            if ans == report.summary:
                try:
                    vqa_ans = self.vqa.answer(img, question)
                    if vqa_ans:
                        ans = vqa_ans
                except Exception as exc:
                    logger.warning("BLIP-VQA answer unavailable: %s", exc)
            report.answer = ans

        annotated = render_annotated_image(img, detections, ocr_tokens)
        return report, annotated

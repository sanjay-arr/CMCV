"""Stage 2 Attribute Verifier (attr): Region-cropped mutually exclusive softmax (Eq. 4)."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np

from cmcv.decomposer import COLOR_ATTRS, canonicalize_attribute, get_attribute_alternatives
from cmcv.schemas import AtomicClaim, BoundingBox, CauseTag, PageEvidence, VerifierEvidence
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.cpu_backends import CPUAttributeEncoder, assess_page_quality
from cmcv.verifiers.object_verifier import ObjectVerifier, _resolve_device

_CLIP_CACHE: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}
_SIGLIP_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}

DEFAULT_NON_EXCLUSIVE = {
    "modern",
    "nice",
    "good",
    "interesting",
    "important",
    "popular",
    "famous",
    "beautiful",
}


class CLIPAttributeEncoder:
    """CLIP/SigLIP region-crop encoder and zero-shot scene classifier (CPU or CUDA via `cmcv[gpu]`)."""

    version = "clip-crop-attr-v2"

    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | None = "auto",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = _resolve_device(device)
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        cache_key = (self.model_name, self.pretrained, self.device)
        if cache_key in _CLIP_CACHE:
            self._model, self._preprocess, self._tokenizer = _CLIP_CACHE[cache_key]
            return
        try:
            import open_clip  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional GPU/vision path
            raise ImportError(
                "CLIPAttributeEncoder requires `open-clip-torch`. Install with `pip install -e '.[gpu]'`."
            ) from exc
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.model_name)
        _CLIP_CACHE[cache_key] = (model, preprocess, tokenizer)
        self._model, self._preprocess, self._tokenizer = model, preprocess, tokenizer

    @staticmethod
    def _format_attribute_prompts(candidate: str, entity: str = "") -> list[str]:
        c = candidate.lower().strip()
        ent = entity.strip()
        if ent:
            # Close-up entity-anchored prompt avoids generic background leakage and color-prior ties
            return [f"a close-up photo of {c} {ent}"]
        if c in COLOR_ATTRS:
            return [f"a photo of something {c} in color"]
        return [f"a photo of a {c} object"]

    def score_prompts(self, image: Any, prompts: list[str]) -> list[float]:
        """Compute raw CLIP cosine similarities between `image` and each text prompt."""
        self._ensure_loaded()
        import torch

        img_tensor = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        txt_tokens = self._tokenizer(prompts).to(self.device)
        with torch.no_grad():
            img_feat = self._model.encode_image(img_tensor)
            txt_feat = self._model.encode_text(txt_tokens)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            cos_sims = (img_feat @ txt_feat.T).squeeze(0).cpu().numpy()
        return [float(s) for s in cos_sims]

    def classify_image(self, image: Any, labels: list[str], temperature: float = 100.0) -> dict[str, float]:
        """Zero-shot classify a whole image over `labels`, returning softmax probabilities."""
        prompts = [f"a {lbl}" for lbl in labels]
        sims = np.array(self.score_prompts(image, prompts), dtype=np.float64)
        logits = temperature * sims
        logits -= np.max(logits)
        exps = np.exp(logits)
        probs = exps / np.sum(exps)
        return {lbl: float(p) for lbl, p in zip(labels, probs, strict=True)}

    def score_attributes(
        self,
        image: Any,
        bbox: BoundingBox,
        candidates: list[str],
        entity: str = "",
    ) -> dict[str, float]:
        w, h = image.size
        x1, y1, x2, y2 = bbox.to_pixels(w, h)
        crop = image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
        prompts: list[str] = []
        slices: list[tuple[int, int]] = []
        for c in candidates:
            plist = self._format_attribute_prompts(c, entity=entity)
            slices.append((len(prompts), len(prompts) + len(plist)))
            prompts.extend(plist)
        all_sims = self.score_prompts(crop, prompts)
        return {
            c: float(np.mean(all_sims[s:e]))
            for c, (s, e) in zip(candidates, slices, strict=True)
        }


class SigLIPAttributeEncoder:
    """SigLIP region-crop encoder using HuggingFace Transformers (`google/siglip-base-patch16-224`)."""

    version = "siglip-crop-attr-v1"

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        device: str | None = "auto",
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        cache_key = (self.model_name, self.device)
        if cache_key in _SIGLIP_CACHE:
            self._processor, self._model = _SIGLIP_CACHE[cache_key]
            return
        from transformers import AutoModel, AutoProcessor

        try:
            proc = AutoProcessor.from_pretrained(self.model_name, local_files_only=True)
            model = AutoModel.from_pretrained(self.model_name, local_files_only=True).to(self.device).eval()
        except (OSError, ValueError):
            proc = AutoProcessor.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        _SIGLIP_CACHE[cache_key] = (proc, model)
        self._processor, self._model = proc, model

    def score_prompts(self, image: Any, prompts: list[str]) -> list[float]:
        """Compute raw SigLIP cosine similarities between `image` and each text prompt."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(
            text=prompts,
            images=image.convert("RGB"),
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
            img_feat = outputs.image_embeds
            txt_feat = outputs.text_embeds
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            cos_sims = (img_feat @ txt_feat.T).squeeze(0).cpu().numpy()
        return [float(s) for s in cos_sims]

    def classify_image(self, image: Any, labels: list[str], temperature: float = 30.0) -> dict[str, float]:
        """Zero-shot classify a whole image over `labels`."""
        prompts = [f"a {lbl}" for lbl in labels]
        sims = np.array(self.score_prompts(image, prompts), dtype=np.float64)
        logits = temperature * sims
        logits -= np.max(logits)
        exps = np.exp(logits)
        probs = exps / np.sum(exps)
        return {lbl: float(p) for lbl, p in zip(labels, probs, strict=True)}

    def score_attributes(
        self,
        image: Any,
        bbox: BoundingBox,
        candidates: list[str],
        entity: str = "",
    ) -> dict[str, float]:
        w, h = image.size
        x1, y1, x2, y2 = bbox.to_pixels(w, h)
        crop = image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
        prompts = [
            f"a close-up photo of {c} {entity}".strip() if entity else f"a photo of something {c}"
            for c in candidates
        ]
        sims = self.score_prompts(crop, prompts)
        return {c: float(s) for c, s in zip(candidates, sims, strict=True)}


def mutually_exclusive_softmax(
    cos_sims: dict[str, float],
    claimed_attr: str,
    alternatives: list[str],
    kappa: float = 12.0,
) -> tuple[float, dict[str, float]]:
    """Compute Eq. 4 temperature-scaled softmax over {a} U A^-."""
    candidates = [claimed_attr] + [a for a in alternatives if a != claimed_attr]
    logits = np.array([kappa * float(cos_sims.get(c, 0.0)) for c in candidates], dtype=np.float64)
    logits -= np.max(logits)
    exps = np.exp(logits)
    probs = exps / np.sum(exps)
    claimed_prob = float(probs[0])
    alt_probs = {cand: float(p) for cand, p in zip(candidates[1:], probs[1:], strict=True)}
    return claimed_prob, alt_probs


class AttributeVerifier(BaseVerifier):
    """Verifies region-cropped visual attributes (tau = attr) via Eq. 4."""

    version = "attr-softmax-v1"

    def __init__(
        self,
        object_verifier: ObjectVerifier | None = None,
        encoder: Any | None = None,
        kappa: float = 12.0,
        gamma_g: float = 0.45,
        non_exclusive_attributes: set[str] | None = None,
    ) -> None:
        self.object_verifier = object_verifier or ObjectVerifier()
        self.encoder = encoder or CPUAttributeEncoder()
        self.kappa = kappa
        self.gamma_g = gamma_g
        self.non_exclusive = {
            a.lower().strip() for a in (non_exclusive_attributes or DEFAULT_NON_EXCLUSIVE)
        }

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        attr = canonicalize_attribute(claim.attribute)
        entity = claim.target_entity.strip()
        if not attr or not entity:
            return self.unjudgeable(page.page_idx, CauseTag.UNJUDGEABLE, self.version)

        if attr in self.non_exclusive:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.NON_EXCLUSIVE,
                self.version,
                details={"attribute": attr},
            )

        alternatives = [canonicalize_attribute(a) for a in (claim.attribute_alternatives or get_attribute_alternatives(attr, entity=entity))]
        alternatives = list(dict.fromkeys(a for a in alternatives if a and a != attr))
        if not alternatives:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.NON_EXCLUSIVE,
                self.version,
                details={"attribute": attr, "reason": "no_mutually_exclusive_alternatives"},
            )

        img = page.load_image()
        quality = assess_page_quality(
            img,
            min_resolution_px=self.object_verifier.min_resolution_px,
            blur_threshold=self.object_verifier.blur_laplacian_threshold,
        )
        if bool(quality["is_degraded"] or page.quality_flags.get("degraded", False)):
            return self.unjudgeable(
                page.page_idx,
                CauseTag.QUALITY_DEGRADED,
                self.version,
                details={"quality": quality},
            )

        # Ground ONLY the bare entity (never leak claimed attribute into detector prompt -> prevents confirmation bias)
        boxes = self.object_verifier.detect_entity(page, entity)
        if not boxes:
            return self.unjudgeable(page.page_idx, CauseTag.NOT_FOUND, self.version)

        candidates = [attr] + alternatives
        eligible = [b for b in boxes if float(b.confidence) >= self.gamma_g]
        if not eligible:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.LOW_RELIABILITY,
                self.version,
                details={"gamma_g": self.gamma_g},
            )

        # For singular entity claims, inspect the primary grounded region (highest confidence).
        # For plural entity claims (e.g. "bars are blue"), compute region-level scores and take
        # the primary consensus / median region so a single noisy box does not dominate.
        is_plural = entity.lower().endswith("s") and not entity.lower().endswith(("ss", "us")) and len(entity) > 3
        target_boxes = eligible if is_plural else [max(eligible, key=lambda b: float(b.confidence))]

        score_sig = inspect.signature(self.encoder.score_attributes)
        per_box_ev: list[VerifierEvidence] = []
        for box in target_boxes:
            g = float(box.confidence)
            if "entity" in score_sig.parameters:
                cos_sims = self.encoder.score_attributes(img, box, candidates, entity=entity)
            else:
                cos_sims = self.encoder.score_attributes(img, box, candidates)
            # Strict Eq. 4: sigma+ = g * s_hat_a, sigma- = g * max_{a' in A^-} s_hat_{a'}
            s_hat_a, alt_probs = mutually_exclusive_softmax(
                cos_sims, attr, alternatives, kappa=self.kappa
            )
            best_alt = max(alt_probs.items(), key=lambda kv: kv[1])
            sigma_plus = float(max(0.0, min(1.0, g * s_hat_a)))
            sigma_minus = float(max(0.0, min(1.0, g * best_alt[1])))
            per_box_ev.append(
                VerifierEvidence(
                    page_idx=page.page_idx,
                    sigma_plus=sigma_plus,
                    sigma_minus=sigma_minus,
                    raw_sigma_plus=sigma_plus,
                    raw_sigma_minus=sigma_minus,
                    bbox=box,
                    cause_tag=CauseTag.NONE,
                    replacement_value=best_alt[0],
                    replacement_confidence=sigma_minus,
                    verifier_version=self.version,
                    details={
                        "g": g,
                        "kappa": self.kappa,
                        "s_hat_a": s_hat_a,
                        "alt_probs": alt_probs,
                        "cos_sims": cos_sims,
                    },
                )
            )

        if len(per_box_ev) == 1:
            return per_box_ev[0]
        # Plural: return the box with highest support only if no other box strongly contradicts, else lowest margin
        best_ev = max(per_box_ev, key=lambda e: e.sigma_plus)
        worst_neg = max(per_box_ev, key=lambda e: e.sigma_minus)
        if worst_neg.sigma_minus > best_ev.sigma_plus:
            return worst_neg
        return best_ev

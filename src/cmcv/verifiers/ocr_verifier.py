"""Stage 2 OCR & Numeric Verifier (ocr): NFKC normalization, anchor matching, and numeric tolerance (Eq. 5)."""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from cmcv.cache import PageCache, compute_image_hash
from cmcv.schemas import (
    AtomicClaim,
    BoundingBox,
    CauseTag,
    OCRToken,
    PageEvidence,
    VerifierEvidence,
)
from cmcv.verifiers.base import BaseVerifier
from cmcv.verifiers.cpu_backends import assess_page_quality, load_ocr_backend

SCALE_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
    "%": 1.0,
}

NUM_UNIT_REGEX = re.compile(
    r"(?<![A-Za-z\d])[$€£¥]?\s*(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(?!\d)\s*"
    r"(?P<unit>%|k|m|b|thousand|million|billion)?(?![A-Za-z])",
    re.I,
)

FUSED_CHART_NUM_REGEX = re.compile(
    r"^\s*[$€£¥]?\s*(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(?=[A-Za-z])"
)


def normalize_ocr_text(text: str) -> str:
    """Apply Unicode NFKC normalization, case folding, and punctuation/whitespace cleanup."""
    nfkc = unicodedata.normalize("NFKC", text)
    folded = nfkc.casefold()
    cleaned = re.sub(r"[^\w\s.%$-]", " ", folded)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_scaled_number(text: str) -> tuple[float, str] | None:
    """Parse numeric value + unit scale (e.g. '$12.5M' -> (12500000.0, 'm'))."""
    nfkc = unicodedata.normalize("NFKC", text).strip()
    m = NUM_UNIT_REGEX.search(nfkc)
    if not m:
        return None
    raw_num = m.group("num").replace(",", "")
    try:
        val = float(raw_num)
    except ValueError:
        return None
    unit = (m.group("unit") or "").lower()
    mult = SCALE_MULTIPLIERS.get(unit, 1.0)
    return val * mult, unit


def claimed_precision_tolerance(claimed_text: str) -> float:
    """Compute rounding tolerance to the claimed decimal precision (paper Eq. 5).

    Example: '4.5' -> 0.05; '4.50' -> 0.005; '12.5M' -> 0.05 * 1e6; '42' -> 0.5.
    """
    nfkc = unicodedata.normalize("NFKC", claimed_text).strip()
    m = NUM_UNIT_REGEX.search(nfkc)
    if not m:
        return 0.0
    raw_num = m.group("num").replace(",", "")
    unit = (m.group("unit") or "").lower()
    mult = SCALE_MULTIPLIERS.get(unit, 1.0)
    if "." in raw_num:
        decimals = len(raw_num.split(".", 1)[1])
        return 0.5 * (10.0 ** (-decimals)) * mult
    return 0.0


def within_numeric_tolerance(
    observed: float,
    claimed: float,
    is_approximate: bool = False,
    exact_eps_abs: float = 0.005,
    exact_eps_rel: float = 0.005,
    approx_eps_abs: float = 0.5,
    approx_eps_rel: float = 0.10,
    claimed_text: str | None = None,
) -> bool:
    """Evaluate Eq. 5: |x_hat - x| <= max(eps_abs, eps_rel * |x|).

    When `claimed_text` is provided and `is_approximate` is False, uses precision-aware
    rounding tolerance (zero beyond rounding to claimed decimal places).
    """
    if is_approximate:
        tol = max(approx_eps_abs, approx_eps_rel * abs(claimed))
    elif claimed_text is not None:
        prec_tol = claimed_precision_tolerance(claimed_text)
        tol = prec_tol if prec_tol > 0.0 else 0.0
    else:
        tol = max(exact_eps_abs, exact_eps_rel * abs(claimed))
    return abs(observed - claimed) <= tol + 1e-12


def _strip_list_index_prefix(text: str) -> str:
    """Remove leading numbered-list prefixes (e.g. '1. Personnel' -> 'Personnel')."""
    return re.sub(r"^\s*\d{1,2}\s*[.)]\s*", "", text).strip()


def _collapse_ws_punct(text: str) -> str:
    """Normalize text ignoring whitespace and punctuation (handles fused RapidOCR tokens)."""
    return re.sub(r"[\s.,:;_/\\-]+", "", normalize_ocr_text(text))


def _table_distance(b1: BoundingBox, b2: BoundingBox) -> float:
    c1 = b1.center
    c2 = b2.center
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    # Tight same-row right-hand cell matching for dense multi-row financial tables (row step ~0.02-0.025)
    if abs(dy) <= 0.018 and dx >= -0.02:
        return abs(dx) + abs(dy) * 2.0
    if abs(dy) <= 0.030 and dx >= 0.0:
        return dx + abs(dy) * 5.0
    if abs(dx) <= 0.06 and dy > 0.0:
        return dy * 1.8
    return math.hypot(dx, dy * 3.0) + 0.15


def _merge_line_phrases(tokens: list[OCRToken], max_span: int = 3) -> list[OCRToken]:
    """Create composite phrase tokens from horizontally adjacent tokens on the same text line."""
    if len(tokens) < 2:
        return list(tokens)
    ordered = sorted(tokens, key=lambda t: (round(t.bbox.center[1], 2), t.bbox.x1))
    merged = list(tokens)
    # Group tokens roughly on the same baseline
    lines: list[list[OCRToken]] = []
    for tok in ordered:
        if lines and abs(tok.bbox.center[1] - lines[-1][-1].bbox.center[1]) <= max(0.018, lines[-1][-1].bbox.height * 0.7):
            lines[-1].append(tok)
        else:
            lines.append([tok])
    for line in lines:
        line.sort(key=lambda t: t.bbox.x1)
        for i in range(len(line)):
            for w_len in range(2, min(max_span, len(line) - i) + 1):
                chunk = line[i : i + w_len]
                # Require consecutive tokens to be reasonably close horizontally
                if any((chunk[j + 1].bbox.x1 - chunk[j].bbox.x2) > 0.06 for j in range(len(chunk) - 1)):
                    break
                phrase_text = " ".join(t.text.strip() for t in chunk if t.text.strip())
                merged.append(
                    OCRToken(
                        text=phrase_text,
                        confidence=min(t.confidence for t in chunk),
                        bbox=BoundingBox(
                            x1=min(t.bbox.x1 for t in chunk),
                            y1=min(t.bbox.y1 for t in chunk),
                            x2=max(t.bbox.x2 for t in chunk),
                            y2=max(t.bbox.y2 for t in chunk),
                            label=phrase_text,
                            confidence=min(t.confidence for t in chunk),
                            page_idx=chunk[0].page_idx,
                        ),
                        page_idx=chunk[0].page_idx,
                    )
                )
    return merged


class OCRVerifier(BaseVerifier):
    """Verifies OCR text and numeric chart/table values (tau = ocr) per Eq. 5."""

    version = "ocr-anchor-v2"

    def __init__(
        self,
        ocr_backend: Any | None = None,
        cache: PageCache | None = None,
        anchor_match_threshold: float = 0.65,
        exact_eps_abs: float = 0.005,
        exact_eps_rel: float = 0.005,
        approx_eps_abs: float = 0.5,
        approx_eps_rel: float = 0.10,
        allow_negative_without_anchor: bool = False,
        min_resolution_px: int = 128,
        blur_laplacian_threshold: float = 25.0,
    ) -> None:
        self.ocr_backend = ocr_backend or load_ocr_backend(prefer_rapid=True, prefer_paddle=False)
        self.cache = cache
        self.anchor_match_threshold = anchor_match_threshold
        self.exact_eps_abs = exact_eps_abs
        self.exact_eps_rel = exact_eps_rel
        self.approx_eps_abs = approx_eps_abs
        self.approx_eps_rel = approx_eps_rel
        self.allow_negative_without_anchor = allow_negative_without_anchor
        self.min_resolution_px = min_resolution_px
        self.blur_laplacian_threshold = blur_laplacian_threshold

    def extract_tokens(self, page: PageEvidence) -> list[OCRToken]:
        """Run or fetch cached OCR tokens for `page`."""
        img = page.load_image()
        ocr_ver = getattr(self.ocr_backend, "version", "ocr")
        page_hash = f"{ocr_ver}:{compute_image_hash(img)}"
        if self.cache is not None:
            cached = self.cache.get_ocr(page_hash)
            if cached is not None:
                return [t.model_copy(update={"page_idx": page.page_idx}) for t in cached]

        tokens = self.ocr_backend.recognize(page)
        if self.cache is not None:
            self.cache.put_ocr(page_hash, tokens)
        return tokens

    def _find_best_anchor(self, anchor_norm: str, tokens: list[OCRToken]) -> tuple[OCRToken | None, float]:
        if not anchor_norm or not tokens:
            return None, 0.0
        anchor_digits = re.findall(r"\d+", anchor_norm)
        anchor_compact = re.sub(r"[\s.,:;_/\\-]+", "", anchor_norm)
        best_tok: OCRToken | None = None
        best_sim = 0.0
        for tok in tokens:
            t_raw_no_idx = _strip_list_index_prefix(tok.text)
            t_norm = normalize_ocr_text(t_raw_no_idx)
            if not t_norm:
                continue
            t_compact = re.sub(r"[\s.,:;_/\\-]+", "", t_norm)
            if t_norm == anchor_norm or (anchor_compact and t_compact == anchor_compact):
                return tok, 1.0
            # Prevent year/numeric code anchors (e.g. "2023") from fuzzy-matching "2020"
            if anchor_digits and re.findall(r"\d+", t_norm) != anchor_digits:
                # Allow chart fused tokens like "71Economy" when anchor itself is non-numeric text
                continue
            sim = SequenceMatcher(None, anchor_norm, t_norm).ratio()
            if anchor_compact and t_compact:
                compact_sim = SequenceMatcher(None, anchor_compact, t_compact).ratio()
                sim = max(sim, compact_sim)
                # Gentle containment boost only when compact_sim is already competitive (prevents
                # 'Overhead' from matching 'TOTAL Exclusive of Overhead' over exact 'Overhead')
                if (
                    len(anchor_compact) >= 5
                    and (anchor_compact in t_compact or (len(t_compact) >= 5 and t_compact in anchor_compact))
                    and not anchor_digits
                    and compact_sim >= 0.55
                ):
                    sim = max(sim, 0.80)
            if sim > best_sim:
                best_sim = sim
                best_tok = tok
        if best_sim >= self.anchor_match_threshold:
            return best_tok, best_sim
        return None, best_sim

    @staticmethod
    def _is_value_like_token(text: str) -> bool:
        """Reject long prose/heading tokens (e.g. '3)Acetate...', 'Source: ... Jan. 10-15') as numeric values."""
        s = text.strip()
        if not s:
            return False
        # Pure/currency/percentage/parenthesized numeric cells
        if re.fullmatch(r"[\(\[$€£¥Ss~+\-\s]*\d[\d,.\s]*(?:%|k|K|m|M|b|B|thousand|million|billion)?[\)\]]?", s):
            return True
        # Compact tokens with high numeric density (e.g. '1,304.95', '25,471')
        alnum = [ch for ch in s if ch.isalnum()]
        if not alnum:
            return False
        digit_frac = sum(1 for ch in alnum if ch.isdigit()) / len(alnum)
        return len(s) <= 18 and digit_frac >= 0.40

    @staticmethod
    def _parse_ocr_number(
        text: str,
        expect_currency: bool = False,
        allow_fused_chart: bool = False,
    ) -> tuple[float, str] | None:
        s = text.strip()
        # Handle typewriter OCR confusion where leading '$' is read as 'S'/'s' (e.g. 'S11,228.00')
        # MUST run BEFORE parse_scaled_number, otherwise regex skips 'S11,' and extracts '228.00'!
        if expect_currency and re.match(r"^[Ss]\s*\d", s):
            fixed = parse_scaled_number("$" + s[1:])
            if fixed is not None:
                return fixed
        parsed = parse_scaled_number(text)
        if parsed is not None:
            return parsed
        # Handle fused chart tokens like '71Economy' or '62Jobs'
        if allow_fused_chart:
            fm = FUSED_CHART_NUM_REGEX.match(s)
            if fm:
                try:
                    return float(fm.group("num").replace(",", "")), ""
                except ValueError:
                    return None
        return None

    def verify_page(self, claim: AtomicClaim, page: PageEvidence) -> VerifierEvidence:
        anchor_raw = (claim.ocr_anchor or claim.target_entity or "").strip()
        claimed_val_raw = (claim.ocr_value or claim.text).strip()
        anchor_norm = normalize_ocr_text(anchor_raw)
        claimed_val_norm = normalize_ocr_text(claimed_val_raw)
        expect_currency = any(sym in claimed_val_raw for sym in ("$", "€", "£", "¥"))

        tokens = self.extract_tokens(page)
        img = page.load_image()
        quality = assess_page_quality(
            img,
            min_resolution_px=self.min_resolution_px,
            blur_threshold=self.blur_laplacian_threshold,
        )
        if bool(quality["is_degraded"] or page.quality_flags.get("degraded", False)):
            return self.unjudgeable(
                page.page_idx,
                CauseTag.QUALITY_DEGRADED,
                self.version,
                details={"quality": quality},
            )
        if not tokens:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.ANCHOR_MISSING,
                self.version,
                details={"reason": "no_ocr_tokens"},
            )

        # Search both individual tokens (RapidOCR often fuses multi-word labels) and merged phrases
        search_tokens = _merge_line_phrases(tokens, max_span=3) if " " in anchor_norm else tokens
        anchor_tok, anchor_sim = self._find_best_anchor(anchor_norm, search_tokens)
        if anchor_tok is None:
            if not self.allow_negative_without_anchor:
                return self.unjudgeable(
                    page.page_idx,
                    CauseTag.ANCHOR_MISSING,
                    self.version,
                    details={"anchor": anchor_raw, "best_sim": anchor_sim},
                )
            return self.unjudgeable(page.page_idx, CauseTag.ANCHOR_MISSING, self.version)

        claimed_num = parse_scaled_number(claimed_val_raw)
        claimed_is_year = bool(
            claimed_val_raw.strip().isdigit()
            and len(claimed_val_raw.strip()) == 4
            and 1900 <= int(claimed_val_raw.strip()) <= 2100
        )
        candidate_tokens: list[tuple[float, OCRToken]] = []

        # Support fused chart tokens like '71Economy' or '62Jobs' AFTER stripping list prefixes like '1.Personnel'
        if claimed_num is not None and not re.findall(r"\d+", anchor_norm):
            cleaned_anchor = _strip_list_index_prefix(anchor_tok.text)
            if FUSED_CHART_NUM_REGEX.match(cleaned_anchor):
                candidate_tokens.append((0.0, anchor_tok))

        # Look for value token nearest to anchor (prefer same row/column or closest spatial distance)
        for tok in tokens:
            if tok is anchor_tok or tok.bbox.ioa(anchor_tok.bbox) >= 0.85:
                continue
            dist = _table_distance(anchor_tok.bbox, tok.bbox)
            if dist > 0.65:
                continue
            if claimed_num is not None:
                if not self._is_value_like_token(tok.text):
                    continue
                parsed_tok = self._parse_ocr_number(
                    tok.text,
                    expect_currency=expect_currency,
                    allow_fused_chart=False,
                )
                if parsed_tok is None:
                    continue
                # Avoid matching axis/header 4-digit years (e.g. '2014') when claimed value is not a year
                tok_s = tok.text.strip()
                if not claimed_is_year and tok_s.isdigit() and len(tok_s) == 4 and 1900 <= int(tok_s) <= 2100:
                    continue
            candidate_tokens.append((dist, tok))

        if not candidate_tokens:
            return self.unjudgeable(
                page.page_idx,
                CauseTag.ANCHOR_MISSING,
                self.version,
                details={"anchor_found": anchor_tok.text, "reason": "no_value_near_anchor"},
            )

        candidate_tokens.sort(key=lambda item: item[0])
        _, nearest_tok = candidate_tokens[0]
        raw_conf = float(min(anchor_tok.confidence, nearest_tok.confidence))
        conf = float(max(0.0, min(1.0, raw_conf * anchor_sim)))
        if anchor_sim >= 0.90 and raw_conf >= 0.85:
            conf = raw_conf

        if claimed_num is not None:
            is_fused = nearest_tok is anchor_tok
            parse_src = _strip_list_index_prefix(nearest_tok.text) if is_fused else nearest_tok.text
            obs_num = self._parse_ocr_number(
                parse_src,
                expect_currency=expect_currency,
                allow_fused_chart=is_fused,
            )
            if obs_num is None:
                return self.unjudgeable(page.page_idx, CauseTag.ANCHOR_MISSING, self.version)
            c_val, c_unit = claimed_num
            o_val, o_unit = obs_num
            # Handle percentage mismatch or scaled number comparison
            if (c_unit == "%") != (o_unit == "%"):
                ok = False
            else:
                ok = within_numeric_tolerance(
                    observed=o_val,
                    claimed=c_val,
                    is_approximate=claim.is_approximate,
                    exact_eps_abs=self.exact_eps_abs,
                    exact_eps_rel=self.exact_eps_rel,
                    approx_eps_abs=self.approx_eps_abs,
                    approx_eps_rel=self.approx_eps_rel,
                    claimed_text=claimed_val_raw if not claim.is_approximate else None,
                )
            sigma_plus = conf if ok else 0.0
            sigma_minus = 0.0 if ok else conf
            return VerifierEvidence(
                page_idx=page.page_idx,
                sigma_plus=sigma_plus,
                sigma_minus=sigma_minus,
                raw_sigma_plus=sigma_plus,
                raw_sigma_minus=sigma_minus,
                bbox=nearest_tok.bbox,
                cause_tag=CauseTag.NONE,
                replacement_value=None if ok else nearest_tok.text,
                replacement_confidence=0.0 if ok else conf,
                verifier_version=self.version,
                details={
                    "anchor": anchor_tok.text,
                    "observed": nearest_tok.text,
                    "observed_val": o_val,
                    "claimed_val": c_val,
                    "within_tolerance": ok,
                },
            )

        # Textual OCR match
        obs_norm = normalize_ocr_text(nearest_tok.text)
        text_sim = SequenceMatcher(None, claimed_val_norm, obs_norm).ratio()
        ok = text_sim >= 0.85
        sigma_plus = conf * text_sim if ok else 0.0
        sigma_minus = 0.0 if ok else conf * (1.0 - text_sim)
        return VerifierEvidence(
            page_idx=page.page_idx,
            sigma_plus=sigma_plus,
            sigma_minus=sigma_minus,
            raw_sigma_plus=sigma_plus,
            raw_sigma_minus=sigma_minus,
            bbox=nearest_tok.bbox,
            cause_tag=CauseTag.NONE,
            replacement_value=None if ok else nearest_tok.text,
            replacement_confidence=0.0 if ok else sigma_minus,
            verifier_version=self.version,
            details={"anchor": anchor_tok.text, "observed": nearest_tok.text, "text_sim": text_sim},
        )

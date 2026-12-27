"""Stage 1: Decoupled atomic claim decomposer, verbatim-quote span aligner, and scope parser."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from difflib import SequenceMatcher
from typing import Any

from cmcv.schemas import AtomicClaim, ClaimType

NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "no": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

COLOR_ATTRS = {
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "purple",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "pink",
    "cyan",
    "blonde",
    "blond",
    "silver",
    "gold",
    "golden",
    "navy",
    "maroon",
    "teal",
    "beige",
    "tan",
    "brunette",
    "auburn",
}

STYLE_ATTRS = {"dashed", "dotted", "solid", "striped", "bold", "hollow", "filled"}
SHAPE_ATTRS = {"circular", "square", "rectangular", "triangular", "round"}
HAIR_AND_SIZE_ATTRS = {"short", "long", "medium", "curly", "straight", "wavy", "big", "large", "small", "tiny", "tall", "wide", "narrow", "thick", "thin"}
MATERIAL_ATTRS = {"wooden", "metal", "metallic", "plastic", "glass", "fabric", "leather", "stone", "brick", "paper"}
EMOTION_ATTRS = {"smiling", "happy", "sad", "angry", "surprised", "neutral"}
STATE_AND_POSTURE_ATTRS = {
    "standing",
    "sitting",
    "lying",
    "running",
    "walking",
    "open",
    "closed",
    "empty",
    "full",
    "clean",
    "dirty",
    "new",
    "old",
    "wet",
    "dry",
    "bright",
    "dark",
    "dim",
    "sunny",
    "cloudy",
    "rainy",
    "snowy",
    "foggy",
    "day",
    "night",
    "sunset",
    "sunrise",
    "sleeveless",
    "long-sleeved",
    "short-sleeved",
}
SUBJECTIVE_ATTRS = {
    "modern",
    "nice",
    "good",
    "interesting",
    "important",
    "popular",
    "famous",
    "beautiful",
}
ALL_KNOWN_ATTRS = (
    COLOR_ATTRS
    | STYLE_ATTRS
    | SHAPE_ATTRS
    | HAIR_AND_SIZE_ATTRS
    | MATERIAL_ATTRS
    | EMOTION_ATTRS
    | STATE_AND_POSTURE_ATTRS
    | SUBJECTIVE_ATTRS
)

COLOR_CANONICAL: dict[str, str] = {
    "grey": "gray",
    "blond": "blonde",
    "brunette": "brown",
    "golden": "gold",
}

GENERAL_COLOR_GROUP: set[str] = {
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
    "cyan",
    "silver",
    "gold",
    "beige",
    "tan",
    "navy",
    "maroon",
    "teal",
}

HAIR_COLOR_GROUP: set[str] = {
    "blonde",
    "brown",
    "black",
    "red",
    "gray",
    "white",
    "auburn",
}

HAIR_ENTITY_TOKENS: set[str] = {"hair", "beard", "mustache", "moustache", "fur", "eyebrow", "eyebrows"}

ATTR_MUTEX_GROUPS: list[set[str]] = [
    GENERAL_COLOR_GROUP,
    {"dashed", "solid", "dotted"},
    {"circular", "square", "rectangular", "triangular", "round"},
    {"filled", "hollow"},
    {"short", "long", "medium"},
    {"curly", "straight", "wavy"},
    {"large", "small", "medium"},
    {"big", "small", "tiny"},
    {"tall", "short"},
    {"wide", "narrow"},
    {"thick", "thin"},
    {"wooden", "metal", "metallic", "plastic", "glass", "fabric", "leather", "stone", "brick", "paper"},
    {"smiling", "happy", "sad", "angry", "surprised", "neutral"},
    {"standing", "sitting", "lying", "running", "walking"},
    {"open", "closed"},
    {"empty", "full"},
    {"clean", "dirty"},
    {"new", "old"},
    {"wet", "dry"},
    {"bright", "dark", "dim"},
    {"sunny", "cloudy", "rainy", "snowy", "foggy"},
    {"day", "night", "sunset", "sunrise"},
    {"sleeveless", "long-sleeved", "short-sleeved"},
]

OBJECT_CENTERED_FRAME_RE = re.compile(
    r"\b(?:his|her|their|its|the\s+(?:person|woman|man|driver|subject|player|dog|cat|car)['\u2019]s)\s+(?:left|right|front|back)\b",
    re.I,
)

APPROX_MARKERS = re.compile(r"\b(about|roughly|approximately|around|nearly|circa)\b|~", re.I)

NON_VISUAL_CONNECTIVES = (
    "therefore",
    "consequently",
    "in summary",
    "in conclusion",
    "this implies",
    "this suggests",
    "overall",
    "as a result",
    "historically",
    "because of market",
    "due to market",
    "caused by",
)

BARE_SPATIAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:to\s+the\s+|on\s+the\s+|at\s+the\s+)?left\s+(?:of|side\s+of)\s+(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,28}?)(?=$|[.,;]|(?:\s+(?:and|while|but|on\s+page|in\s+fig)\b))",
            re.I,
        ),
        "left-of",
    ),
    (
        re.compile(
            r"\b(?:to\s+the\s+|on\s+the\s+|at\s+the\s+)?right\s+(?:of|side\s+of)\s+(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,28}?)(?=$|[.,;]|(?:\s+(?:and|while|but|on\s+page|in\s+fig)\b))",
            re.I,
        ),
        "right-of",
    ),
]

SPATIAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:the\s+)?(?P<e1>[a-z0-9][a-z0-9\s\-]{0,30}?)\s+(?:is|are)\s+"
            r"(?:located\s+|positioned\s+)?(?:at|to|on)?\s*(?:the\s+)?left\s+(?:of|side\s+of)\s+"
            r"(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,30}?)(?=$|[.,;])",
            re.I,
        ),
        "left-of",
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<e1>[a-z0-9][a-z0-9\s\-]{0,30}?)\s+(?:is|are)\s+"
            r"(?:located\s+|positioned\s+)?(?:at|to|on)?\s*(?:the\s+)?right\s+(?:of|side\s+of)\s+"
            r"(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,30}?)(?=$|[.,;])",
            re.I,
        ),
        "right-of",
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<e1>[a-z0-9][a-z0-9\s\-]{0,30}?)\s+(?:is|are)\s+"
            r"(?:located\s+|positioned\s+)?(?:above|on\s+top\s+of|over)\s+"
            r"(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,30}?)(?=$|[.,;])",
            re.I,
        ),
        "above",
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<e1>[a-z0-9][a-z0-9\s\-]{0,30}?)\s+(?:is|are)\s+"
            r"(?:located\s+|positioned\s+)?(?:below|under|beneath|underneath)\s+"
            r"(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,30}?)(?=$|[.,;])",
            re.I,
        ),
        "below",
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<e1>[a-z0-9][a-z0-9\s\-]{0,30}?)\s+(?:is|are)\s+"
            r"(?:located\s+|positioned\s+)?(?:inside|within)\s+"
            r"(?:the\s+)?(?P<e2>[a-z0-9][a-z0-9\s\-]{0,30}?)(?=$|[.,;])",
            re.I,
        ),
        "inside",
    ),
]


def parse_page_scope(text: str) -> list[int] | None:
    """Parse explicit page/figure references P_i ⊆ {1..k}, or None if unscoped."""
    pages: list[int] = []
    # Match "pages 1 and 3" / "pages 1, 2"
    multi_matches = re.finditer(
        r"\b(?:pages?|figs?\.?|figures?)\s+((?:\d+(?:\s*(?:,|and|&)\s*\d+)*))",
        text,
        re.I,
    )
    for m in multi_matches:
        nums = re.findall(r"\d+", m.group(1))
        for n in nums:
            val = int(n)
            if val >= 1 and val not in pages:
                pages.append(val)
    return pages if pages else None


def canonicalize_attribute(attr: str) -> str:
    """Normalize common spelling variants (e.g. grey->gray, blond->blonde)."""
    a = attr.lower().strip()
    return COLOR_CANONICAL.get(a, a)


def get_attribute_alternatives(attr: str, entity: str = "") -> list[str]:
    """Return mutually exclusive alternatives A^- for a visual attribute."""
    a = canonicalize_attribute(attr)
    ent_tokens = set(re.findall(r"[a-z]+", entity.lower())) if entity else set()
    if a in HAIR_COLOR_GROUP and (ent_tokens & HAIR_ENTITY_TOKENS):
        return sorted(HAIR_COLOR_GROUP - {a})
    if a in {"blonde", "auburn"}:
        return sorted(HAIR_COLOR_GROUP - {a})
    for group in ATTR_MUTEX_GROUPS:
        if a in group:
            return sorted(group - {a})
    return []


def align_quote_to_response(
    response: str,
    quote: str,
    fuzzy_threshold: float = 0.85,
    used_spans: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Align a verbatim quote to exact [l_i, r_i) character span in `response`.

    1. Exact substring match first (skipping already-occupied ranges when duplicates exist).
    2. Sentence-level token fuzzy match >= `fuzzy_threshold`.
    Returns None if alignment fails.
    """
    if not quote or not response:
        return None

    occupied = used_spans or []

    def _overlaps_used(s: int, e: int) -> bool:
        return any(max(s, os_) < min(e, oe_) for os_, oe_ in occupied)

    # 1. Exact substring search
    start = 0
    while True:
        idx = response.find(quote, start)
        if idx == -1:
            break
        end = idx + len(quote)
        if not _overlaps_used(idx, end):
            return (idx, end)
        start = idx + 1

    # Case-insensitive exact match fallback
    lower_resp = response.lower()
    lower_q = quote.lower().strip()
    start = 0
    while True:
        idx = lower_resp.find(lower_q, start)
        if idx == -1:
            break
        end = idx + len(lower_q)
        if not _overlaps_used(idx, end):
            return (idx, end)
        start = idx + 1

    # 2. Token-level fuzzy match within sentences
    q_tokens = re.findall(r"\S+", lower_q)
    if not q_tokens:
        return None

    best_score = 0.0
    best_span: tuple[int, int] | None = None

    # Split into sentences keeping character offsets
    for sent_match in re.finditer(r"[^.!?\n]+[.!?\n]?", response):
        sent_start = sent_match.start()
        sent_text = sent_match.group(0)
        tok_matches = list(re.finditer(r"\S+", sent_text))
        if not tok_matches:
            continue

        s_tokens = [m.group(0).lower().strip(",.;:") for m in tok_matches]
        q_clean = [t.strip(",.;:") for t in q_tokens]
        n_q = len(q_clean)
        min_w = max(1, n_q - 2)
        max_w = min(len(s_tokens), n_q + 2)

        for w in range(min_w, max_w + 1):
            for i in range(0, len(s_tokens) - w + 1):
                window = s_tokens[i : i + w]
                seq_ratio = SequenceMatcher(None, " ".join(q_clean), " ".join(window)).ratio()
                tok_overlap = len(set(q_clean) & set(window)) / max(1, len(set(q_clean) | set(window)))
                score = 0.7 * seq_ratio + 0.3 * tok_overlap
                if score >= fuzzy_threshold and score > best_score:
                    cand_s = sent_start + tok_matches[i].start()
                    cand_e = sent_start + tok_matches[i + w - 1].end()
                    if not _overlaps_used(cand_s, cand_e):
                        best_score = score
                        best_span = (cand_s, cand_e)

    return best_span


def merge_overlapping_spans(claims: list[AtomicClaim]) -> list[AtomicClaim]:
    """Deterministically resolve overlapping claim spans so output spans are strictly disjoint."""
    if len(claims) <= 1:
        return sorted(claims, key=lambda c: (c.span[0], c.span[1]))

    type_priority = {
        ClaimType.OCR: 5,
        ClaimType.SPA: 4,
        ClaimType.CNT: 3,
        ClaimType.ATTR: 2,
        ClaimType.OBJ: 1,
    }
    ordered = sorted(
        claims,
        key=lambda c: (
            c.span[0],
            -type_priority.get(c.claim_type, 0),
            -(c.span[1] - c.span[0]),
            c.claim_id,
        ),
    )

    accepted: list[AtomicClaim] = []
    for cand in ordered:
        cs, ce = cand.span
        if ce <= cs:
            continue
        overlap_idx: int | None = None
        for idx, prev in enumerate(accepted):
            ps, pe = prev.span
            if max(cs, ps) < min(ce, pe):
                overlap_idx = idx
                break
        if overlap_idx is None:
            accepted.append(cand)
        else:
            prev = accepted[overlap_idx]
            # If candidate has strictly higher type priority and fits within or supersedes, keep higher priority
            p_prio = type_priority.get(prev.claim_type, 0)
            c_prio = type_priority.get(cand.claim_type, 0)
            if c_prio > p_prio:
                accepted[overlap_idx] = cand
            # Otherwise discard overlapping lower-priority candidate deterministically

    accepted.sort(key=lambda c: (c.span[0], c.span[1]))
    return accepted


class BaseDecomposer(ABC):
    """Abstract Stage 1 claim decomposer D."""

    def __init__(self, fuzzy_threshold: float = 0.85) -> None:
        self.fuzzy_threshold = fuzzy_threshold
        self.last_unaligned_claims: list[str] = []

    @abstractmethod
    def decompose(self, response: str, max_pages: int | None = None) -> list[AtomicClaim]:
        """Extract aligned, non-overlapping AtomicClaims from draft response y_t."""


class RuleBasedDecomposer(BaseDecomposer):
    """Deterministic zero-cost Stage 1 decomposer covering obj, attr, cnt, spa, ocr claims."""

    def __init__(self, fuzzy_threshold: float = 0.85) -> None:
        super().__init__(fuzzy_threshold=fuzzy_threshold)

    @staticmethod
    def _is_non_visual_clause(clause: str) -> bool:
        low = clause.strip().lower()
        if not low:
            return True
        for prefix in NON_VISUAL_CONNECTIVES:
            if low.startswith(prefix):
                # Allow if clause still contains an explicit visual anchor like numbers/colors/objects
                has_digit = bool(re.search(r"\d", low))
                has_attr = any(re.search(rf"\b{a}\b", low) for a in ALL_KNOWN_ATTRS)
                has_spatial = any(p.search(clause) for p, _ in SPATIAL_PATTERNS)
                if not (has_digit or has_attr or has_spatial):
                    return True
        return False

    @staticmethod
    def _clean_entity(raw: str) -> str:
        cleaned = re.sub(r"^(?:and|or|but|while|then)\s+", "", raw.strip(), flags=re.I)
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.I)
        cleaned = re.sub(
            r"^(?:colou?r|shape|size|style|type|appearance)\s+of\s+(?:the\s+|a\s+|an\s+)?",
            "",
            cleaned,
            flags=re.I,
        )
        cleaned = re.sub(r"^[a-z0-9\s\-]+['\u2019]s\s+", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s+(?:on|in)\s+(?:page|fig\.?|figure)\s+\d+.*$", "", cleaned, flags=re.I)
        return cleaned.strip(" .,;:")

    def decompose(self, response: str, max_pages: int | None = None) -> list[AtomicClaim]:
        self.last_unaligned_claims = []
        if not response or not response.strip():
            return []

        raw_claims: list[AtomicClaim] = []
        used_spans: list[tuple[int, int]] = []
        claim_counter = 0

        def next_id() -> str:
            nonlocal claim_counter
            claim_counter += 1
            return f"c{claim_counter}"

        # Split response into sentence/clause chunks while preserving decimals (4.5) and thousands commas (11,228.00)
        clause_iter = re.finditer(r"(?:[^.,;\n]|(?<=\d)[.,](?=\d))+", response)
        sentence_scope: list[int] | None = None

        for clause_match in clause_iter:
            clause = clause_match.group(0)
            c_start = clause_match.start()

            # Reset sentence-level scope only if this is a brand-new sentence
            if (
                c_start > 0
                and response[c_start - 1] in ".!?\n"
                and not (
                    response[c_start - 1] == "."
                    and c_start >= 2
                    and response[c_start - 2].isdigit()
                    and response[c_start : c_start + 1].isdigit()
                )
            ):
                sentence_scope = None

            if self._is_non_visual_clause(clause):
                continue

            local_scope = parse_page_scope(clause)
            # Only propagate scope forward across commas if the clause was purely an intro phrase (e.g. "On page 2, ...")
            is_pure_scope_intro = bool(
                local_scope is not None
                and re.fullmatch(
                    r"\s*(?:on|in|from|see)?\s*(?:pages?|figs?\.?|figures?)\s+\d+(?:\s*(?:,|and|&)\s*\d+)*\s*",
                    clause,
                    re.I,
                )
            )
            if is_pure_scope_intro:
                sentence_scope = local_scope
            effective_scope = local_scope if local_scope is not None else sentence_scope
            if effective_scope is not None and max_pages is not None:
                effective_scope = [p for p in effective_scope if 1 <= p <= max_pages] or effective_scope

            cited_pages = list(local_scope) if local_scope else (list(sentence_scope) if sentence_scope else [])
            is_approx = bool(APPROX_MARKERS.search(clause))
            is_obj_frame = bool(OBJECT_CENTERED_FRAME_RE.search(clause))

            # Track spans claimed within this clause so sub-claims stay disjoint
            clause_occupied: list[tuple[int, int]] = []

            def _claim_span_local(
                local_s: int,
                local_e: int,
                base: int = c_start,
                occ: list[tuple[int, int]] = clause_occupied,
            ) -> tuple[int, int] | None:
                gs, ge = base + local_s, base + local_e
                if any(max(gs, os_) < min(ge, oe_) for os_, oe_ in occ):
                    return None
                occ.append((gs, ge))
                used_spans.append((gs, ge))
                return (gs, ge)

            # 1. Check Spatial patterns
            spatial_matched = False
            for pattern, rel_name in SPATIAL_PATTERNS:
                for m in pattern.finditer(clause):
                    span = _claim_span_local(m.start(), m.end())
                    if span is None:
                        continue
                    e1 = self._clean_entity(m.group("e1"))
                    e2 = self._clean_entity(m.group("e2"))
                    quote = response[span[0] : span[1]]
                    raw_claims.append(
                        AtomicClaim(
                            claim_id=next_id(),
                            text=f"{e1} is {rel_name} {e2}",
                            quote=quote,
                            claim_type=ClaimType.SPA,
                            span=span,
                            page_scope=effective_scope,
                            cited_pages=cited_pages,
                            target_entity=e1,
                            secondary_entity=e2,
                            relation=rel_name,
                            metadata={"object_centered_frame": True} if is_obj_frame else {},
                        )
                    )
                    spatial_matched = True

            # Flag explicit object-centered spatial frame statements so SpatialVerifier returns (0, 0)
            if not spatial_matched and is_obj_frame:
                om = OBJECT_CENTERED_FRAME_RE.search(clause)
                if om is not None:
                    span = _claim_span_local(om.start(), om.end())
                    if span is not None:
                        raw_claims.append(
                            AtomicClaim(
                                claim_id=next_id(),
                                text=response[span[0] : span[1]],
                                quote=response[span[0] : span[1]],
                                claim_type=ClaimType.SPA,
                                span=span,
                                page_scope=effective_scope,
                                cited_pages=cited_pages,
                                target_entity="",
                                secondary_entity="",
                                relation="object-centered",
                                metadata={"object_centered_frame": True},
                            )
                        )
                        spatial_matched = True

            # 2. Check OCR / Numeric anchor-value patterns
            ocr_matched = False
            ocr_patterns = [
                # e.g., "the 2023 value is 4.5" or "Revenue in 2024 is $12.5M" or "Personnel is $11,228.00"
                re.compile(
                    r"(?:^|\b(?:and|while|but)\s+)?\b(?:the\s+)?(?P<anchor>(?!and\b|while\b|but\b)[A-Za-z0-9][A-Za-z0-9\s\-]{1,35}?)\s+"
                    r"(?:value\s+)?(?:is|was|equals?|:)\s*"
                    r"(?:(?:about|roughly|approximately|around|nearly)\s+|~\s*)?"
                    r"(?P<val>[$€£¥]?\s*-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:%|k|K|m|M|b|B|million|billion|thousand)?)(?=$|[\s.,;!?])",
                    re.I,
                ),
                # e.g., "labeled 'Total' with value 420" or "reads '420'"
                re.compile(
                    r"\b(?:labeled|labelled|reads|shows)\s+[\"'](?P<anchor>[^\"']+)[\"']\s*"
                    r"(?:with\s+value\s+(?P<val>[$€£¥]?\s*-?\d+(?:[.,]\d+)?\s*(?:%|k|m|b)?))?",
                    re.I,
                ),
            ]
            for ocr_pat in ocr_patterns:
                for m in ocr_pat.finditer(clause):
                    anchor = self._clean_entity(m.group("anchor"))
                    val = (m.groupdict().get("val") or "").strip()
                    # Avoid capturing pure count phrases like "there are 3" or "total is 3 bars"
                    if anchor.lower() in {"there", "it", "this", "that"}:
                        continue
                    if not val and not anchor:
                        continue
                    # Clean trailing words like "value" from anchor
                    anchor = re.sub(r"\s+value$", "", anchor, flags=re.I).strip()
                    # Keep span starting at anchor (excluding leading conjunctions like "and ")
                    local_s = m.start("anchor")
                    # Include "the " before anchor if immediately preceding
                    prefix_slice = clause[m.start() : local_s]
                    the_idx = prefix_slice.lower().rfind("the ")
                    if the_idx != -1:
                        local_s = m.start() + the_idx
                    local_e = m.end()
                    while local_e > local_s and clause[local_e - 1].isspace():
                        local_e -= 1
                    span = _claim_span_local(local_s, local_e)
                    if span is None:
                        continue
                    quote = response[span[0] : span[1]]
                    raw_claims.append(
                        AtomicClaim(
                            claim_id=next_id(),
                            text=f"{anchor}: {val}" if val else anchor,
                            quote=quote,
                            claim_type=ClaimType.OCR,
                            span=span,
                            page_scope=effective_scope,
                            cited_pages=cited_pages,
                            target_entity=anchor,
                            ocr_anchor=anchor,
                            ocr_value=val if val else anchor,
                            is_approximate=is_approx,
                        )
                    )
                    ocr_matched = True

            # Extract attribute alternative canonicalization consistently
            if spatial_matched or ocr_matched:
                # Allow non-overlapping count/object/attribute claims in the same clause (e.g. "the 2023 value is 4.5 and there are 3 red bars")
                remaining_has_and = bool(re.search(r"\b(?:and|while|but)\b", clause, re.I))
                if not remaining_has_and:
                    continue

            # 3. Check Count + optional Attribute + Entity patterns
            # e.g., "three blue bars", "4 red circles", "two dogs"
            num_words_alt = "|".join(NUMBER_WORDS.keys())
            cnt_pat = re.compile(
                rf"\b(?P<num>{num_words_alt}|\d+)\s+"
                rf"(?:(?P<attr>{'|'.join(sorted(ALL_KNOWN_ATTRS))})\s+)?"
                rf"(?P<ent>[a-z][a-z\-]{{1,25}}(?:\s+[a-z][a-z\-]{{1,20}})?)",
                re.I,
            )
            cnt_matched = False
            last_cnt_entity = ""
            pos = 0
            while True:
                m = cnt_pat.search(clause, pos)
                if m is None:
                    break
                # Never treat page/figure indices (e.g. "on page 2 shows three ...") as object counts!
                prefix = clause[: m.start("num")]
                if re.search(r"\b(?:pages?|figs?\.?|figures?|turns?|sections?|tables?|eqs?\.?|equations?)\s+$", prefix, re.I):
                    pos = m.end("num")
                    continue
                num_str = m.group("num").lower()
                count_val = NUMBER_WORDS[num_str] if num_str in NUMBER_WORDS else int(num_str)
                attr_val = canonicalize_attribute(m.group("attr") or "")
                ent_raw = m.group("ent").strip()
                # Strip trailing prepositions/page references from entity
                ent_clean = re.split(
                    r"\s+(?:and|or|but|while|on|in|at|with|that|which|is|are|was|were|left|right|above|below|inside)\b",
                    ent_raw,
                    maxsplit=1,
                    flags=re.I,
                )[0].strip()
                if not ent_clean or ent_clean.lower().split()[0] in {
                    "page", "pages", "figure", "fig", "percent", "shows", "show", "has", "have", "contains", "depicts",
                }:
                    pos = m.end("num")
                    continue
                pos = m.end()

                # Claim span for count word/digit alone so Stage 4 replaces just the count!
                cnt_span = _claim_span_local(m.start("num"), m.end("num"))
                if cnt_span is not None:
                    full_ent = f"{attr_val} {ent_clean}".strip() if attr_val else ent_clean
                    last_cnt_entity = ent_clean
                    raw_claims.append(
                        AtomicClaim(
                            claim_id=next_id(),
                            text=f"{count_val} {full_ent}",
                            quote=response[cnt_span[0] : cnt_span[1]],
                            claim_type=ClaimType.CNT,
                            span=cnt_span,
                            page_scope=effective_scope,
                            cited_pages=cited_pages,
                            target_entity=full_ent,
                            expected_count=count_val,
                            attribute=attr_val,
                        )
                    )
                    cnt_matched = True

                # If an attribute adjective was present, also emit an ATTR claim on the adjective span
                if attr_val:
                    attr_span = _claim_span_local(m.start("attr"), m.end("attr"))
                    if attr_span is not None:
                        raw_claims.append(
                            AtomicClaim(
                                claim_id=next_id(),
                                text=f"{ent_clean} is {attr_val}",
                                quote=response[attr_span[0] : attr_span[1]],
                                claim_type=ClaimType.ATTR,
                                span=attr_span,
                                page_scope=effective_scope,
                                cited_pages=cited_pages,
                                target_entity=ent_clean,
                                attribute=attr_val,
                                attribute_alternatives=get_attribute_alternatives(attr_val, entity=ent_clean),
                            )
                        )

            # Support paper Section 4.1 example: "the chart on page 2 shows three blue bars left of the legend"
            if cnt_matched and not spatial_matched and last_cnt_entity:
                for b_pat, b_rel in BARE_SPATIAL_PATTERNS:
                    for bm in b_pat.finditer(clause):
                        span = _claim_span_local(bm.start(), bm.end())
                        if span is None:
                            continue
                        e2 = self._clean_entity(bm.group("e2"))
                        if not e2:
                            continue
                        raw_claims.append(
                            AtomicClaim(
                                claim_id=next_id(),
                                text=f"{last_cnt_entity} is {b_rel} {e2}",
                                quote=response[span[0] : span[1]],
                                claim_type=ClaimType.SPA,
                                span=span,
                                page_scope=effective_scope,
                                cited_pages=cited_pages,
                                target_entity=last_cnt_entity,
                                secondary_entity=e2,
                                relation=b_rel,
                                metadata={"object_centered_frame": True} if is_obj_frame else {},
                            )
                        )
                        spatial_matched = True

            if cnt_matched:
                continue

            # 4. Attribute + Object without explicit count
            # e.g., "the bar is blue", "the colour of the woman's dress is green", "the building looks modern"
            attr_pred_pat = re.compile(
                rf"\b(?:the\s+|a\s+|an\s+)?(?P<ent>[a-z0-9][a-z0-9\s\-'\u2019]{{1,35}}?)\s+"
                rf"(?:is|are|looks?|appears?)\s+"
                rf"(?P<attr>{'|'.join(sorted(ALL_KNOWN_ATTRS))})\b",
                re.I,
            )
            attr_matched = False
            for m in attr_pred_pat.finditer(clause):
                ent = self._clean_entity(m.group("ent"))
                attr = canonicalize_attribute(m.group("attr"))
                span = _claim_span_local(m.start("attr"), m.end("attr"))
                if span is not None and ent:
                    raw_claims.append(
                        AtomicClaim(
                            claim_id=next_id(),
                            text=f"{ent} is {attr}",
                            quote=response[span[0] : span[1]],
                            claim_type=ClaimType.ATTR,
                            span=span,
                            page_scope=effective_scope,
                            cited_pages=cited_pages,
                            target_entity=ent,
                            attribute=attr,
                            attribute_alternatives=get_attribute_alternatives(attr, entity=ent),
                        )
                    )
                    attr_matched = True

            if not attr_matched:
                # e.g. "the woman is wearing a green dress", "the creature has a blue body"
                wear_attr_pat = re.compile(
                    rf"\b(?:wearing|has|have|holds?|holding|with)\s+(?:a|an|the)?\s*"
                    rf"(?P<attr>{'|'.join(sorted(ALL_KNOWN_ATTRS))})\s+"
                    rf"(?P<ent>[a-z][a-z\-]{{1,25}})\b",
                    re.I,
                )
                for m in wear_attr_pat.finditer(clause):
                    ent = self._clean_entity(m.group("ent"))
                    attr = canonicalize_attribute(m.group("attr"))
                    span = _claim_span_local(m.start("attr"), m.end("attr"))
                    if span is not None and ent:
                        raw_claims.append(
                            AtomicClaim(
                                claim_id=next_id(),
                                text=f"{ent} is {attr}",
                                quote=response[span[0] : span[1]],
                                claim_type=ClaimType.ATTR,
                                span=span,
                                page_scope=effective_scope,
                                cited_pages=cited_pages,
                                target_entity=ent,
                                attribute=attr,
                                attribute_alternatives=get_attribute_alternatives(attr, entity=ent),
                            )
                        )
                        attr_matched = True

            if attr_matched:
                continue

            # 5. Object presence / existential pattern
            # e.g., "a dashed trend line is shown", "there is a dog", "a car is visible"
            obj_patterns = [
                re.compile(
                    r"\bthere\s+(?:is|are)\s+(?:a|an|the)?\s*"
                    r"(?P<ent>[a-z0-9][a-z0-9\s\-]{1,35}?)(?=$|\s+on\s+page|\s+in\s+fig)",
                    re.I,
                ),
                re.compile(
                    r"\b(?:a|an|the)\s+(?P<ent>[a-z0-9][a-z0-9\s\-]{1,35}?)\s+"
                    r"(?:is|are)\s+(?:shown|visible|present|depicted|displayed)\b",
                    re.I,
                ),
            ]
            obj_matched = False
            for obj_pat in obj_patterns:
                for m in obj_pat.finditer(clause):
                    ent = self._clean_entity(m.group("ent"))
                    if not ent:
                        continue
                    span = _claim_span_local(m.start(), m.end())
                    if span is None:
                        continue
                    raw_claims.append(
                        AtomicClaim(
                            claim_id=next_id(),
                            text=f"{ent} is present",
                            quote=response[span[0] : span[1]],
                            claim_type=ClaimType.OBJ,
                            span=span,
                            page_scope=effective_scope,
                            cited_pages=cited_pages,
                            target_entity=ent,
                        )
                    )
                    obj_matched = True

            # Check if an inline attribute noun phrase exists in existential object (e.g. "red circle")
            if not obj_matched:
                adj_noun_pat = re.compile(
                    rf"\b(?P<attr>{'|'.join(sorted(ALL_KNOWN_ATTRS))})\s+"
                    rf"(?P<ent>[a-z][a-z\-]{{1,25}})\b",
                    re.I,
                )
                for m in adj_noun_pat.finditer(clause):
                    attr = m.group("attr").lower().strip()
                    ent = m.group("ent").lower().strip()
                    span = _claim_span_local(m.start("attr"), m.end("attr"))
                    if span is not None:
                        raw_claims.append(
                            AtomicClaim(
                                claim_id=next_id(),
                                text=f"{ent} is {attr}",
                                quote=response[span[0] : span[1]],
                                claim_type=ClaimType.ATTR,
                                span=span,
                                page_scope=effective_scope,
                                cited_pages=cited_pages,
                                target_entity=ent,
                                attribute=attr,
                                attribute_alternatives=get_attribute_alternatives(attr),
                            )
                        )

        return merge_overlapping_spans(raw_claims)


class OpenAICompatibleDecomposer(BaseDecomposer):
    """LLM-backed decoupled Stage 1 decomposer D using structured JSON + span alignment."""

    SYSTEM_PROMPT = (
        "You are an atomic visual claim decomposer. Extract factual visual claims from the response.\n"
        "Return a JSON object {\"claims\": [...]} where each item has:\n"
        "- quote: exact verbatim substring from the response\n"
        "- claim_type: one of ['obj', 'attr', 'cnt', 'spa', 'ocr']\n"
        "- text: canonical atomic claim\n"
        "- target_entity: primary visual object\n"
        "- secondary_entity: (for spa) second visual object\n"
        "- relation: (for spa) one of ['left-of', 'right-of', 'above', 'below', 'inside']\n"
        "- attribute: (for attr) claimed attribute\n"
        "- expected_count: (for cnt) integer count\n"
        "- ocr_anchor: (for ocr) label/header\n"
        "- ocr_value: (for ocr) value string\n"
        "- page_scope: list of 1-indexed page integers if explicitly stated, else null\n"
        "Exclude non-visual connectives and causal speculation."
    )

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key: str | None = None,
        fuzzy_threshold: float = 0.85,
    ) -> None:
        super().__init__(fuzzy_threshold=fuzzy_threshold)
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def align_structured_claims(
        self,
        response: str,
        raw_items: list[dict[str, Any]],
        max_pages: int | None = None,
    ) -> list[AtomicClaim]:
        """Align raw decomposer JSON items to `response` using exact -> fuzzy aligner."""
        self.last_unaligned_claims = []
        used_spans: list[tuple[int, int]] = []
        aligned: list[AtomicClaim] = []

        for idx, item in enumerate(raw_items, start=1):
            quote = str(item.get("quote", "")).strip()
            span = align_quote_to_response(
                response,
                quote,
                fuzzy_threshold=self.fuzzy_threshold,
                used_spans=used_spans,
            )
            if span is None:
                self.last_unaligned_claims.append(quote or str(item.get("text", "")))
                continue
            used_spans.append(span)
            ctype = ClaimType(str(item.get("claim_type", "obj")).lower())
            scope = item.get("page_scope") or parse_page_scope(quote)
            if scope is not None and max_pages is not None:
                scope = [int(p) for p in scope if 1 <= int(p) <= max_pages] or None

            attr = canonicalize_attribute(str(item.get("attribute", "")))
            target_ent = str(item.get("target_entity", ""))
            alts = item.get("attribute_alternatives") or (
                get_attribute_alternatives(attr, entity=target_ent) if attr else []
            )

            aligned.append(
                AtomicClaim(
                    claim_id=f"c{idx}",
                    text=str(item.get("text", quote)),
                    quote=response[span[0] : span[1]],
                    claim_type=ctype,
                    span=span,
                    page_scope=scope,
                    cited_pages=parse_page_scope(quote) or (list(scope) if scope else []),
                    target_entity=target_ent,
                    secondary_entity=str(item.get("secondary_entity", "")),
                    relation=str(item.get("relation", "")),
                    attribute=attr,
                    attribute_alternatives=list(alts),
                    expected_count=item.get("expected_count"),
                    ocr_anchor=str(item.get("ocr_anchor", "")),
                    ocr_value=str(item.get("ocr_value", "")),
                    is_approximate=bool(APPROX_MARKERS.search(quote)),
                )
            )
        return merge_overlapping_spans(aligned)

    def decompose(self, response: str, max_pages: int | None = None) -> list[AtomicClaim]:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": response},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:  # pragma: no cover - network API
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return self.align_structured_claims(
            response, parsed.get("claims", []), max_pages=max_pages
        )


class HuggingFaceDecomposer(OpenAICompatibleDecomposer):
    """Decoupled local instruction-tuned Stage 1 decomposer D using HuggingFace Transformers."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "auto",
        fuzzy_threshold: float = 0.85,
        max_new_tokens: int = 512,
    ) -> None:
        super().__init__(model=model, fuzzy_threshold=fuzzy_threshold)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._hf_model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._hf_model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        dtype = torch.bfloat16 if "cuda" in dev else torch.float32
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            self.model,
            torch_dtype=dtype,
        ).to(dev).eval()
        self.device = dev

    @staticmethod
    def _extract_json_block(raw_text: str) -> dict[str, Any]:
        text = raw_text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                return {"claims": []}
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return {"claims": []}

    def decompose(self, response: str, max_pages: int | None = None) -> list[AtomicClaim]:
        if not response or not response.strip():
            return []
        self._ensure_loaded()
        import torch

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": response},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = out_ids[:, inputs.input_ids.shape[1] :]
        content = self._tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0]
        parsed = self._extract_json_block(content)
        return self.align_structured_claims(
            response, parsed.get("claims", []), max_pages=max_pages
        )

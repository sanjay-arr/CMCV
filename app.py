"""Interactive Streamlit Web Dashboard for CMCV Image Analysis & Hallucination Mitigation."""

from __future__ import annotations

import json

import streamlit as st
from PIL import Image

from cmcv.analyzer import ImageAnalyzer, render_annotated_image
from cmcv.calibration import PerTypeCalibrator
from cmcv.config import load_config
from cmcv.pipeline import CMCVPipeline, resolve_verifier_backend
from cmcv.schemas import PageEvidence

st.set_page_config(page_title="CMCV — Vision RAG Verifier & Image Analyzer", layout="wide")
st.title("CMCV: Vision RAG Verifier & Full Image Analyzer")
st.caption("Cross-Modal Consistency Verification with GroundingDINO + CLIP/SigLIP + RapidOCR + Deterministic Span Mitigation")


@st.cache_resource
def get_analyzer() -> ImageAnalyzer:
    return ImageAnalyzer()


@st.cache_resource
def get_pipeline(backend_mode: str, attr_encoder: str, calibrator_json: str | None) -> CMCVPipeline:
    resolved = resolve_verifier_backend(backend_mode)
    cfg = load_config(
        overrides={
            "verifiers": {
                "backend": resolved,
                "attribute": {"encoder": attr_encoder},
            }
        }
    )
    calibrator = PerTypeCalibrator.from_dict(json.loads(calibrator_json)) if calibrator_json else None
    return CMCVPipeline(config=cfg, calibrator=calibrator)


with st.sidebar:
    st.header("Settings")
    backend_choice = st.selectbox("Verifier Backend", ["auto", "vision", "cpu"], index=0)
    attr_encoder_choice = st.selectbox("Attribute Encoder (Eq. 4)", ["clip", "siglip"], index=0)
    cal_file = st.file_uploader("Fitted Calibrator JSON (optional)", type=["json"])
    calibrator_json = cal_file.getvalue().decode("utf-8") if cal_file is not None else None
    mode = st.radio(
        "Mode",
        ["Full Image Analyzer & Q&A", "Verify & Mitigate Draft Claims"],
    )
    custom_labels_str = st.text_input(
        "Custom Detection Labels (optional, comma-separated)",
        placeholder="e.g. dress, woman, eye, hand, apple",
    )

uploaded_files = st.file_uploader(
    "Upload one or more page images (PNG, JPG, WEBP)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload an image (photo, cartoon, chart, or document table) to analyze or verify claims.")
    st.stop()

pil_images = [Image.open(f).convert("RGB") for f in uploaded_files]

if mode == "Full Image Analyzer & Q&A":
    question = st.text_input(
        "Ask a question about the image (optional)",
        placeholder="e.g. What color is the dress? / How many eyes are there? / What is the Revenue value?",
    )
    if st.button("Analyze Image(s)", type="primary"):
        analyzer = get_analyzer()
        labels = [s.strip() for s in custom_labels_str.split(",") if s.strip()] or None
        for idx, (f, img) in enumerate(zip(uploaded_files, pil_images, strict=True), start=1):
            st.subheader(f"Page {idx}: {f.name}")
            with st.spinner(f"Running scene classification, object detection, color scoring, and OCR on {f.name}..."):
                report, annotated = analyzer.analyze(img, question=question or None, custom_labels=labels)
            col1, col2 = st.columns(2)
            with col1:
                st.image(annotated, caption="Annotated Detections & OCR Boxes", use_container_width=True)
            with col2:
                st.markdown(f"**Top Scene:** `{report.top_scene}` ({report.scene_scores.get(report.top_scene, 0.0):.1%})")
                if report.answer:
                    st.success(f"**Answer:** {report.answer}")
                st.markdown(f"**Summary:** {report.summary}")
                st.markdown("**Top Scene Probabilities:**")
                st.json(dict(list(report.scene_scores.items())[:5]))
                if report.detections:
                    st.markdown("**Detected Objects & Colors:**")
                    st.dataframe(
                        [
                            {
                                "label": d.label,
                                "det_conf": d.confidence,
                                "color": d.dominant_color,
                                "color_conf": d.color_confidence,
                                "bbox": f"[{d.bbox.x1:.2f}, {d.bbox.y1:.2f}, {d.bbox.x2:.2f}, {d.bbox.y2:.2f}]",
                            }
                            for d in report.detections
                        ],
                        use_container_width=True,
                    )
                if report.ocr_text:
                    st.markdown(f"**Extracted OCR Text:** `{report.ocr_text}`")

else:
    query = st.text_input("Query (q_t)", value="Verify the visual claims.")
    draft = st.text_area(
        "Draft Statement to Verify & Fix (y_t)",
        value="The colour of the woman's dress is green.",
        height=100,
    )
    if st.button("Verify & Mitigate", type="primary"):
        pipe = get_pipeline(backend_choice, attr_encoder_choice, calibrator_json)
        pages = [
            PageEvidence(page_id=f.name, page_idx=idx, image=img)
            for idx, (f, img) in enumerate(zip(uploaded_files, pil_images, strict=True), start=1)
        ]
        with st.spinner("Running 4-stage CMCV verification..."):
            result = pipe.run_turn(query=query, evidence_pages=pages, draft_response=draft)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Draft Response (`y_t`):**")
            st.warning(result.draft_response)
        with col2:
            st.markdown("**Mitigated Response (`y^_t`):**")
            st.success(result.mitigated_response)

        if result.reverification_summary.get("enabled"):
            rs = result.reverification_summary
            st.caption(
                f"Active backend: `{pipe.active_backend}` ({attr_encoder_choice}) | "
                f"Re-verification passed: `{rs.get('passed')}` "
                f"(checked={rs.get('n_checked', 0)}, residual_contradicted={rs.get('residual_contradicted', 0)})"
            )

        st.markdown("### Claim-Level Verdicts & Provenance")
        if result.verification_results:
            st.dataframe(
                [
                    {
                        "type": vr.claim.claim_type.value,
                        "quote": vr.claim.quote,
                        "entity": vr.claim.target_entity,
                        "verdict": vr.verdict.value,
                        "S+": round(vr.s_plus, 3),
                        "S-": round(vr.s_minus, 3),
                        "theta+": round(vr.theta_plus, 3),
                        "theta-": round(vr.theta_minus, 3),
                        "cause": vr.cause_tag.value,
                        "page": vr.provenance.best_page_idx,
                        "page_mismatch": vr.provenance.page_attribution_mismatch,
                    }
                    for vr in result.verification_results
                ],
                use_container_width=True,
            )
        else:
            st.info("No verifiable atomic claims extracted from draft.")

        # Show evidence bounding boxes on corresponding pages
        for idx, (f, img) in enumerate(zip(uploaded_files, pil_images, strict=True), start=1):
            page_boxes = [
                vr.provenance.best_bbox
                for vr in result.verification_results
                if vr.provenance.best_page_idx == idx and vr.provenance.best_bbox is not None
            ]
            if page_boxes:
                from cmcv.analyzer import DetectedObjectInfo

                infos = [
                    DetectedObjectInfo(label=b.label or "evidence", confidence=b.confidence, bbox=b)
                    for b in page_boxes
                ]
                st.image(
                    render_annotated_image(img, infos),
                    caption=f"Page {idx} ({f.name}) Grounding Evidence",
                    use_container_width=True,
                )

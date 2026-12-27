"""Command-line interface for CMCV (`cmcv verify`, `cmcv analyze`, `cmcv ui`, `cmcv calibrate`, `cmcv bench`, `cmcv plot`)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import typer

from cmcv.calibration import PerTypeCalibrator
from cmcv.config import load_config
from cmcv.pipeline import CMCVPipeline, resolve_verifier_backend
from cmcv.schemas import ClaimType, PageEvidence


def _configure_quiet_runtime() -> None:
    """Suppress noisy third-party HF/transformers progress bars and deprecation banners."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    try:
        from transformers.utils import logging as tf_logging

        tf_logging.set_verbosity_error()
    except ImportError:
        pass


def _is_question_or_instruction(text: str) -> bool:
    low = text.strip().lower()
    if low.endswith("?"):
        return True
    return bool(
        re.match(
            r"^(?:what|which|who|where|when|why|how|is|are|do|does|did|can|could|check|verify|summarize|describe|tell)\b",
            low,
        )
    )


app = typer.Typer(
    name="cmcv",
    help="Cross-Modal Consistency Verification (CMCV) CLI for Vision RAG & Image Analysis.",
    add_completion=False,
)


@app.command()
def verify(
    image: list[Path] = typer.Option(..., "--image", "-i", help="Path(s) to retrieved page images (1-indexed order)."),
    draft: str | None = typer.Option(None, "--draft", "-d", help="Draft VLM response y_t to verify and mitigate."),
    query: str = typer.Option("Verify the visual claims.", "--query", "-q", help="User query q_t."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config."),
    calibration: Path | None = typer.Option(None, "--calibration", help="Optional fitted calibrator JSON file."),
    ablation: str | None = typer.Option(None, "--ablation", help="Optional Table 6 ablation preset."),
    backend: str = typer.Option("auto", "--backend", "-b", help="Verifier backend: auto | vision | cpu."),
    attr_encoder: str | None = typer.Option(None, "--attr-encoder", help="Attribute encoder: clip | siglip."),
    json_out: bool = typer.Option(False, "--json", help="Emit full TurnResult JSON."),
) -> None:
    """Verify a draft response (or auto-answer a question) against page images and emit mitigated output."""
    _configure_quiet_runtime()
    pages = [
        PageEvidence(page_id=p.stem, page_idx=idx, image_path=str(p))
        for idx, p in enumerate(image, start=1)
    ]
    resolved = resolve_verifier_backend(backend)
    overrides: dict[str, object] = {"verifiers": {"backend": resolved}}
    if attr_encoder:
        overrides["verifiers"]["attribute"] = {"encoder": attr_encoder}  # type: ignore[index]
    cfg = load_config(config_path=config, ablation_name=ablation, overrides=overrides)
    calibrator = None
    if calibration is not None:
        calibrator = PerTypeCalibrator.from_dict(json.loads(calibration.read_text(encoding="utf-8")))
    pipe = CMCVPipeline(config=cfg, ablation_name=ablation, calibrator=calibrator)

    draft_text = draft
    if not draft_text:
        if not _is_question_or_instruction(query):
            # User passed a declarative claim via -q without -d; verify it directly
            draft_text = query
        else:
            from cmcv.analyzer import ImageAnalyzer

            analyzer = ImageAnalyzer()
            statements: list[str] = []
            for idx, p_path in enumerate(image, start=1):
                ans = analyzer.quick_answer(p_path, query)
                if len(image) > 1:
                    statements.append(f"On page {idx}, {ans[0].lower() + ans[1:]}")
                else:
                    statements.append(ans)
            draft_text = " ".join(statements)

    result = pipe.run_turn(query=query, evidence_pages=pages, draft_response=draft_text)
    if json_out:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(f"Draft:     {result.draft_response}")
    typer.echo(f"Mitigated: {result.mitigated_response}")
    typer.echo("\nClaims:")
    for vr in result.verification_results:
        mm_flag = " [PAGE MISMATCH]" if vr.provenance.page_attribution_mismatch else ""
        typer.echo(
            f"  - [{vr.claim.claim_type.value}] '{vr.claim.quote}' -> {vr.verdict.value}{mm_flag} "
            f"(S+={vr.s_plus:.3f}/{vr.theta_plus:.3f}, S-={vr.s_minus:.3f}/{vr.theta_minus:.3f}, "
            f"tag={vr.cause_tag.value}, page={vr.provenance.best_page_idx})"
        )
    if result.reverification_summary.get("enabled"):
        rs = result.reverification_summary
        typer.echo(
            f"\nRe-verification: checked={rs.get('n_checked', 0)}, "
            f"residual_contradicted={rs.get('residual_contradicted', 0)}, passed={rs.get('passed', True)}"
        )


@app.command()
def analyze(
    image: Path = typer.Option(..., "--image", "-i", help="Path to image to classify and analyze."),
    question: str | None = typer.Option(None, "--question", "-q", help="Optional question to answer from the image."),
    labels: str | None = typer.Option(None, "--labels", "-l", help="Comma-separated custom object labels to detect."),
    save_annotated: Path | None = typer.Option(None, "--save-annotated", help="Optional path to save bounding-box annotated image."),
    json_out: bool = typer.Option(False, "--json", help="Emit full ImageAnalysisReport JSON."),
) -> None:
    """Classify scene, detect objects + colors, extract OCR text, and answer questions for any image."""
    _configure_quiet_runtime()
    from cmcv.analyzer import ImageAnalyzer

    custom = [s.strip() for s in labels.split(",") if s.strip()] if labels else None
    analyzer = ImageAnalyzer()
    report, annotated = analyzer.analyze(image, question=question, custom_labels=custom)

    if save_annotated is not None:
        save_annotated.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(save_annotated)

    if json_out:
        typer.echo(report.model_dump_json(indent=2))
        return

    typer.echo(f"Image:       {image} ({report.width}x{report.height}, degraded={report.quality.get('is_degraded', False)})")
    typer.echo(f"Top Scene:   {report.top_scene} ({report.scene_scores.get(report.top_scene, 0.0):.1%})")
    if report.answer:
        typer.echo(f"Answer:      {report.answer}")
    typer.echo("\nDetected Objects & Colors:")
    if report.detections:
        for det in report.detections:
            typer.echo(
                f"  - {det.label} (det={det.confidence:.2f}, color={det.dominant_color} [{det.color_confidence:.2f}], "
                f"box=[{det.bbox.x1:.2f}, {det.bbox.y1:.2f}, {det.bbox.x2:.2f}, {det.bbox.y2:.2f}])"
            )
    else:
        typer.echo("  (none above threshold)")
    typer.echo("\nOCR Text:")
    typer.echo(f"  {report.ocr_text or '(none detected)'}")
    if save_annotated is not None:
        typer.echo(f"\nAnnotated image saved to: {save_annotated}")


@app.command()
def ui(
    port: int = typer.Option(8501, "--port", "-p", help="Port for Streamlit web dashboard."),
) -> None:
    """Launch the interactive CMCV Web UI dashboard."""
    app_path = Path(__file__).resolve().parents[2] / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)]
    raise typer.Exit(code=subprocess.call(cmd))


@app.command()
def calibrate(
    input_json: Path = typer.Option(..., "--input", "-i", help="JSON file with calibration samples per ClaimType."),
    output_json: Path = typer.Option(Path("results/calibration_report.json"), "--output", "-o"),
    method: str = typer.Option("temperature", "--method", help="temperature | isotonic"),
    epsilon: float = typer.Option(0.05, "--epsilon", help="Target FP rate epsilon for Wilson LCB."),
) -> None:
    """Fit per-type Temperature/Isotonic calibrators + Wilson LCB thresholds and report ECE."""
    data = json.loads(input_json.read_text(encoding="utf-8"))
    calibrator = PerTypeCalibrator(method=method)
    report: dict[str, dict[str, float]] = {}
    for type_key, payload in data.items():
        ctype = ClaimType(type_key)
        report[type_key] = calibrator.fit_type(
            ctype,
            raw_sigma_plus=payload["raw_sigma_plus"],
            pos_labels=payload["pos_labels"],
            raw_sigma_minus=payload["raw_sigma_minus"],
            neg_labels=payload["neg_labels"],
            target_epsilon=epsilon,
        )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))
    cal_out = output_json.with_name(output_json.stem + "_calibrator.json")
    cal_out.write_text(json.dumps(calibrator.to_dict(), indent=2), encoding="utf-8")
    typer.echo(f"Saved fitted calibrator to: {cal_out}")


@app.command()
def bench(
    mode: str = typer.Option("local", "--mode", help="local | r1 | r2 | r3 | r4"),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Dataset root for public GPU benchmarks (R1-R4)."),
    out_dir: Path = typer.Option(Path("results"), "--out-dir"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run local CPU benchmark suite or wired public R1-R4 benchmark runners."""
    if mode == "local":
        from benchmarks.run_local_benchmark import run_all_local_benchmarks

        summary = run_all_local_benchmarks(output_dir=out_dir, seed=seed)
        typer.echo(json.dumps(summary["headline"], indent=2))
        return

    from benchmarks.regimes import run_public_regime

    if data_dir is None:
        typer.echo("Error: --data-dir is required for public benchmark regimes (r1/r2/r3/r4).", err=True)
        raise typer.Exit(code=2)
    res = run_public_regime(regime=mode, data_dir=data_dir, output_dir=out_dir)
    typer.echo(json.dumps(res, indent=2))


@app.command()
def plot(
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    assets_dir: Path = typer.Option(Path("assets"), "--assets-dir"),
) -> None:
    """Generate analytical paper Fig. 2(a,b,c) and benchmark PNG charts into `assets/`."""
    from scripts.generate_paper_figures import generate_all_figures

    paths = generate_all_figures(results_dir=results_dir, assets_dir=assets_dir)
    for p in paths:
        typer.echo(f"Generated: {p}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

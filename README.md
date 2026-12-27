# Cross-Modal Consistency Verification (CMCV) for Vision RAG

[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-blue)](#testing--verification)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reference implementation of:

> **Cross-Modal Consistency Verification for Fine-Grained Hallucination Detection and Mitigation in Vision Retrieval-Augmented Generation**  
> **Authors:** Dr. Resmi R Nair, Dr. K. Michael Mahesh, Dr. Aswini J, Akash M, Sanjay G, Keerthan D — *Saveetha Engineering College (Autonomous), Chennai, India*

---

## Overview

Vision Retrieval-Augmented Generation (Vision RAG) retrieves visual page images (documents, charts, diagrams, scenes) and conditions a black-box LVLM generator on multi-page evidence plus dialogue history. CMCV implements the decoupled 4-stage post-generation verification and span-mitigation pipeline (**Algorithm 1**):

1. **Stage 1 — Typed Atomic Claim Decomposition (Eq. 1):**  
   Extracts `a_i = (c_i, tau_i, s_i)` with `tau_i ∈ {obj, attr, cnt, spa, ocr}`, exact/fuzzy verbatim quote alignment, explicit page-scope resolution (`P_i` or unscoped `J_i = {1..k}`), non-visual connective exclusion, and `cited_pages` propagation for page-attribution mismatch detection. Backends: `rule`, `openai`, and `huggingface` (`Qwen/Qwen2.5-1.5B-Instruct` or configurable).
2. **Stage 2 — Evidence-Routed Typed Verifiers (Table 3, Eqs. 2–5):**  
   Every verifier returns dual scores `(sigma+, sigma-) ∈ [0, 1]^2` and strictly returns `(0.0, 0.0)` with a structured `CauseTag` whenever it cannot judge (missing anchor, quality degradation, non-exclusive attribute, crowding/range overflow, near-tie spatial dead zone, object-centered frame, or unscoped absence).
   - **`obj` (Grounding DINO):** Max box confidence; absence refutation `rho_ij * (1 - sigma+)` allowed **only** for page-scoped non-degraded claims.
   - **`cnt` (Eq. 2):** Exact `O(|B|^2)` Poisson-binomial DP after NMS with page-quality guard, crowding guard, unscoped multi-page false-conflict suppression, and mean-centered perceptual deduplication + PMF convolution for cross-page totals.
   - **`spa` (Eq. 3):** Same-page grounding guard (`g1, g2 >= gamma_g`), signed directional margin / IoA containment, spatial dead zone `|m_r| < mu`, object-centered frame abstention, and multi-instance sign-consensus guard.
   - **`attr` (Eq. 4):** Region-cropped (bare-entity grounded, never leaking the claimed attribute into the detector) mutually exclusive softmax with **CLIP** or **SigLIP**, strictly honoring `sigma+ = g * s_hat_a` and `sigma- = g * max_{a' in A^-} s_hat_{a'}` with calibration-fitted `kappa`.
   - **`ocr` (Eq. 5):** RapidOCR / PaddleOCR / CPU fallback with NFKC normalization, phrase-level multi-word anchor matching, list-index prefix stripping, fused chart token support, typewriter `$` ↔ `S` normalization, prose-token rejection, and precision-aware rounding tolerance (wider tolerance only for explicit approximation qualifiers).
3. **Stage 3 — Calibration, Scope-Dependent Aggregation & 3-Way Verdict (Eqs. 6–8):**  
   Per-type Temperature Scaling or Isotonic Regression (excluding `(0, 0)` unjudgeable samples from logit fitting), empirical `kappa` fitting, empirical per-`k` threshold support with Eq. 7 analytical fallback, and mutually exclusive 3-way verdicts (`Supported`, `Contradicted`, `Unverifiable`).
4. **Stage 4 — Right-to-Left Span Mitigation & Verified-Only History (Eq. 9):**  
   Deterministic right-to-left template replacements / excision / hedging, single re-verification pass with `reverification_summary`, non-factual hedge exclusion from next-turn retrieval queries, and verified-only dialogue history `H_t`.

---

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# For NVIDIA RTX 50-series (sm_120) install CUDA 12.8 PyTorch first:
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install CMCV with GPU vision verifiers, RapidOCR, Streamlit UI, and dev tools:
.\.venv\Scripts\python.exe -m pip install -e ".[gpu,ocr,ui,dev]"
```

For CPU-only usage:
```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

---

## Quickstart & CLI Usage

```powershell
# 1. Verify claims across one or more real images (with fitted calibrator)
.\.venv\Scripts\cmcv.exe verify `
  -i page1.jpg `
  -i page2.png `
  -d "There is a red fire hydrant on page 1. On page 2, Personnel is `$11,228.00 and Travel Budget is `$500.00." `
  --backend vision `
  --calibration results\real_complex_calibrator.json

# 2. Full image analyzer (scene classification, detections + colors, OCR, Q&A)
.\.venv\Scripts\cmcv.exe analyze -i photo.jpg -q "What color is the fire hydrant?" --save-annotated annotated.png

# 3. Interactive Streamlit Web UI
.\.venv\Scripts\cmcv.exe ui

# 4. Fit per-type calibrators and Wilson LCB thresholds from labeled samples
.\.venv\Scripts\cmcv.exe calibrate --input calibration_samples.json --method temperature --epsilon 0.05

# 5. Reproduce the Table 4 worked example (synthetic CPU smoke test)
.\.venv\Scripts\python.exe scripts\demo_worked_example.py
```

---

## Real Complex-Image Evaluation (Non-Circular, Held-Out Test Split)

> **Why the old "95.2% / 96%" number was misleading:** The earlier local benchmark evaluated only **25 synthetic flat white-background PIL-drawn claims** using pixel-threshold/glyph-template CPU heuristics matching the exact font used to draw them. It is kept only as a pipeline smoke test (`benchmarks/run_local_benchmark.py`).

To evaluate honestly per **Section 5**, `scripts/eval_complex_real_benchmark.py` tests **real vision backbones** (`IDEA-Research/grounding-dino-base` on CUDA, `OpenCLIP ViT-B-32` / `SigLIP base-patch16-224` on CUDA, `RapidOCR` ONNX) on **601 claims across real complex images** with **zero oracle bounding boxes** and a **disjoint, source-stratified, image-grouped split** (`cal = 271`, `test = 330`):
- **100 real cluttered COCO val2017 photos** (`obj` adversarial/popular + unscoped absence, `cnt` exact vs off-by-1, `spa` clear vs dead-zone near-ties + cross-page traps, degraded/blurred copies).
- **58 visually verified `ocr` & `attr` claims** across scanned **DocVQA** financial tables/forms, **ChartQA** Pew Research line charts (including missing-anchor and graphical-only abstentions), and real **COCO** object crops (including non-exclusive subjective attributes).

### Reproduce the Real Evaluation

```powershell
# 1. Fetch public COCO val2017 + ChartQA + DocVQA + HallusionBench samples into gitignored data/raw/complex_real/
.\.venv\Scripts\python.exe scripts\extract_coco_parquet.py   # after downloading COCO val parquet
.\.venv\Scripts\python.exe scripts\eval_complex_real_benchmark.py --max-coco 100 --attr-encoder clip --out-dir results --out-prefix real_complex
.\.venv\Scripts\python.exe scripts\eval_complex_real_benchmark.py --max-coco 100 --attr-encoder siglip --out-dir results --out-prefix real_complex_siglip
.\.venv\Scripts\python.exe scripts\plot_real_results.py
```

### Held-Out Test Summary (`n = 330` real claims, CLIP `ViT-B-32`, `kappa = 130.66`)

| Operating Point / Ablation | Exact Acc. | Macro F1 | Supp. F1 | Contra. F1 | Unver. F1 | Abst. Acc. | FCR (C\|S) | FCR (any) | Coverage | Sel. Acc. | ECE | Brier | McNemar *p* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full CMCV (Cal. Balanced)** | **0.8394** | **0.8181** | **0.8421** | **0.8591** | **0.7532** | 0.9355 | 0.1457 | 0.2053 | 0.8606 | 0.8732 | 0.2084 | 0.1746 | 1.0000 |
| Full CMCV (Uncalibrated) | 0.7485 | 0.7025 | 0.7970 | 0.7971 | 0.5133 | 0.9355 | 0.1192 | 0.2848 | 0.7515 | 0.8790 | 0.1875 | 0.1657 | 0.0000 |
| Wilson Temp (`ε = 0.05`) | 0.2879 | 0.2783 | 0.0886 | 0.5302 | 0.2160 | **1.0000** | **0.0662** | 0.9536 | 0.2242 | 0.8649 | 0.1145 | 0.1292 | 0.0000 |
| Wilson Iso (`ε = 0.05`) | 0.6455 | 0.6112 | 0.6862 | 0.7652 | 0.3822 | 0.9677 | 0.0993 | 0.4570 | 0.6182 | **0.8971** | **0.0947** | **0.0997** | 0.0000 |
| `no_typed_routing` | 0.5515 | 0.5139 | 0.6442 | 0.4907 | 0.4068 | 0.7742 | 0.0927 | 0.3046 | 0.7364 | 0.6502 | 0.1154 | 0.2321 | 0.0000 |
| `no_geometry_layer` | 0.7000 | 0.7158 | 0.7062 | 0.6765 | 0.7647 | 0.8387 | 0.2119 | 0.2517 | 0.8879 | 0.6997 | 0.1352 | 0.2176 | 0.0000 |
| `binary_verdict` | 0.7727 | 0.5415 | 0.7692 | 0.8553 | 0.0000 | 0.0000 | 0.1722 | 0.1722 | 1.0000 | 0.7727 | 0.2012 | 0.1764 | 0.0013 |
| `fixed_theta_plus` | 0.8364 | 0.8117 | 0.8392 | 0.8591 | 0.7368 | 0.9032 | 0.1457 | 0.2053 | 0.8636 | 0.8702 | 0.2062 | 0.1746 | 1.0000 |
| `no_page_binding` | 0.8121 | 0.7614 | 0.8293 | 0.8439 | 0.6111 | 0.7097 | 0.1457 | 0.2119 | 0.8758 | 0.8512 | 0.1939 | 0.1778 | 0.0039 |

*95% bootstrap CI on Full CMCV (Cal. Balanced) exact accuracy: **`[0.800, 0.879]`**.*

### Per-Claim-Type Breakdown (`Full CMCV, Calibrated Balanced`, Held-Out Real Test)

| Claim Type | *n* | Exact Acc. | Supp. F1 | Contra. F1 | Abst. Acc. | FCR (C\|S) | Sel. Acc. | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `obj` (COCO + POPE-adv) | 128 | 0.867 | 0.850 | 0.862 | 0.889 | 0.127 | 0.848 | 0.120 |
| `cnt` (COCO Eq. 2 DP) | 108 | 0.824 | 0.816 | 0.845 | 0.981 | 0.241 | 0.840 | 0.233 |
| `spa` (COCO Eq. 3 geom.) | 64 | 0.875 | 0.920 | 0.920 | 1.000 | **0.000** | **1.000** | 0.477 |
| `ocr` (DocVQA + ChartQA) | 19 | 0.737 | 0.824 | 0.833 | 1.000 | **0.000** | **1.000** | **0.016** |
| `attr` (CLIP `ViT-B-32`) | 11 | 0.636 | 0.571 | 0.727 | 1.000 | 0.400 | 0.750 | 0.279 |
| `attr` (SigLIP `base-16`) | 11 | 0.273 | 0.000 | 0.571 | 1.000 | 0.000 | 1.000 | 0.558 |

### R3 Multi-Page Distractor Pool Sweep (`k ∈ {1, 3, 6, 10}`)

| Pool Size *k* | Gold-Present Acc. (`Full` / `Fixed θ+` / `Binary`) | Gold-Removed Abstention Acc. (`Full` / `Fixed θ+` / `Binary`) |
| ---: | :---: | :---: |
| 1 | `0.542` / `0.542` / `0.458` | **`0.708`** / `0.667` / `0.000` |
| 3 | `0.292` / `0.500` / `0.458` | **`0.542`** / `0.375` / `0.000` |
| 6 | `0.208` / `0.417` / `0.458` | **`0.542`** / `0.292` / `0.000` |
| 10 | `0.167` / `0.458` / `0.458` | **`0.500`** / `0.333` / `0.000` |

> **Honest negative finding (per Section 5):** Raising `theta+(|J_i|)` analytically via Eq. 7 sharply protects abstention when the gold page is missing (`0.500` vs `0.333` at `k=10` and `0.000` for binary), while over-suppressing recall on gold-present unscoped queries (`0.167` vs `0.458` at `k=10`). Similarly, strict Wilson LCB at `ε = 0.05` on a modest calibration set drives `theta+` near `1.0` (cutting FCR to `0.066` and ECE to `0.116`, at the cost of `0.224` coverage). Larger domain calibration splits and empirical per-`k` threshold tuning are required to balance coverage and risk control.

### Generated Real-Image Benchmark Figures (`assets/`)

![Real Per-Type Performance and 3x3 Confusion Matrix](assets/real_per_type_confusion.png)
![Real Table 6 Ablations & Calibration](assets/real_ablation_comparison.png)
![Real R3 Multi-Page Distractor Sweep](assets/real_r3_multipage_sweep.png)

---

## Synthetic CPU Smoke Benchmark (`benchmarks/run_local_benchmark.py`)

For zero-GPU CI verification of algorithmic invariants (Eqs. 1–10 and scripted `R4` drift plumbing), `benchmarks/run_local_benchmark.py` runs on **25 flat PIL-rendered scenes** (`results/local_benchmark_results.json`, `results/ablation_summary.csv`, `results/r4_drift.csv`, `results/latency_breakdown.csv`). **Do not cite these synthetic CPU smoke numbers as real-image accuracy.**

---

## Testing & Verification

```powershell
.\.venv\Scripts\ruff.exe check src benchmarks scripts tests
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts\demo_worked_example.py
```

---

## BibTeX Citation

```bibtex
@inproceedings{cmcv2026,
  title       = {Cross-Modal Consistency Verification for Fine-Grained Hallucination Detection and Mitigation in Vision Retrieval-Augmented Generation},
  author      = {Nair, Resmi R. and Mahesh, K. Michael and Aswini, J. and Akash, M. and Sanjay, G. and Keerthan, D.},
  booktitle   = {Saveetha Engineering College (Autonomous), Chennai, India},
  year        = {2026}
}
```

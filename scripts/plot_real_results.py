"""Generates publication-ready figures from real complex image benchmark results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    }
)


def plot_real_per_type_and_confusion(data: dict, assets_dir: Path) -> Path:
    test_m = data["test_summary"].get("calibrated_balanced") or data["test_summary"]["uncalibrated"]
    by_type = test_m.get("by_type", {})
    types = [t for t in ("obj", "cnt", "spa", "attr", "ocr") if t in by_type]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left panel: Per-claim-type F1 & Accuracy
    ax = axes[0]
    x = np.arange(len(types))
    w = 0.25
    acc = [by_type[t]["exact_accuracy"] for t in types]
    sf1 = [by_type[t]["supported_f1"] for t in types]
    cf1 = [by_type[t]["contradicted_f1"] for t in types]

    b1 = ax.bar(x - w, acc, width=w, label="Exact Acc.", color="#2b6cb0")
    b2 = ax.bar(x, sf1, width=w, label="Supported F1", color="#2f855a")
    b3 = ax.bar(x + w, cf1, width=w, label="Contradicted F1", color="#c53030")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t.upper()}\n(n={by_type[t]['n_claims']})" for t in types])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Per-Claim-Type Performance (Held-Out Real Images)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    # Right panel: 3x3 Confusion Matrix
    ax2 = axes[1]
    labels = ["Supported", "Contradicted", "Unverifiable"]
    cm_dict = test_m.get("confusion_matrix", {})
    mat = np.array([[cm_dict.get(g, {}).get(p, 0) for p in labels] for g in labels], dtype=np.int64)
    im = ax2.imshow(mat, cmap="Blues")
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(["Pred\nSupp.", "Pred\nContra.", "Pred\nUnver."])
    ax2.set_yticklabels(["Gold Supp.", "Gold Contra.", "Gold Unver."])
    ax2.set_title("3-Way Verdict Confusion Matrix (Test Split)")
    vmax = max(1, int(mat.max()))
    for r in range(3):
        for c in range(3):
            color = "white" if mat[r, c] > vmax * 0.55 else "black"
            ax2.text(c, r, str(mat[r, c]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path = assets_dir / "real_per_type_confusion.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_real_r3_sweep(data: dict, assets_dir: Path) -> Path:
    r3 = data["r3_multipage_sweep"]
    ks = [1, 3, 6, 10]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Left: Gold-present exact accuracy / FCR vs k
    ax = axes[0]
    for variant, label, color, marker in [
        ("full_cmcv", "Full CMCV (Eq. 7 scope θ+)", "#2b6cb0", "o"),
        ("fixed_theta_plus", "Fixed θ+(1) ablation", "#dd6b20", "s"),
        ("binary_verdict", "Binary verdict ablation", "#c53030", "^"),
    ]:
        ys = [r3["gold_present"][str(k)][variant]["exact_accuracy"] for k in ks]
        ax.plot(ks, ys, marker=marker, linewidth=2.1, color=color, label=label)
    ax.set_title("R3 Gold-Present: Exact Accuracy vs. Pool Size k")
    ax.set_xlabel("Retrieved Pool Size k")
    ax.set_ylabel("Exact 3-Way Accuracy")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # Right: Gold-removed abstention accuracy vs k
    ax2 = axes[1]
    for variant, label, color, marker in [
        ("full_cmcv", "Full CMCV (3-way + scope θ+)", "#2f855a", "o"),
        ("fixed_theta_plus", "Fixed θ+(1) ablation", "#dd6b20", "s"),
        ("binary_verdict", "Binary verdict ablation", "#c53030", "^"),
    ]:
        ys = [r3["gold_removed"][str(k)][variant]["abstention_accuracy"] for k in ks]
        ax2.plot(ks, ys, marker=marker, linewidth=2.1, color=color, label=label)
    ax2.set_title("R3 Gold-Removed: Abstention Accuracy vs. Pool Size k")
    ax2.set_xlabel("Distractor Pool Size k")
    ax2.set_ylabel("Abstention Accuracy")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=True)

    fig.tight_layout()
    out_path = assets_dir / "real_r3_multipage_sweep.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_real_ablations(data: dict, assets_dir: Path) -> Path:
    abls = data["ablations"]
    order = [
        ("full_cmcv_calibrated_bal", "Full CMCV\n(Cal. Bal.)"),
        ("full_cmcv_uncalibrated", "Full CMCV\n(Uncal.)"),
        ("full_cmcv_wilson_eps05", "Wilson Temp.\n(ε=0.05)"),
        ("full_cmcv_isotonic_eps05", "Wilson Iso.\n(ε=0.05)"),
        ("no_typed_routing", "No Typed\nRouting"),
        ("no_geometry_layer", "No Geom.\nLayer"),
        ("binary_verdict", "Binary\nVerdict"),
        ("fixed_theta_plus", "Fixed\nθ+(1)"),
        ("no_page_binding", "No Page\nBinding"),
    ]
    present = [(k, lbl) for k, lbl in order if k in abls]
    x = np.arange(len(present))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12.6, 4.7))
    acc = [abls[k]["exact_accuracy"] for k, _ in present]
    mf1 = [abls[k]["macro_f1"] for k, _ in present]
    fcr = [abls[k]["false_correction_rate"] for k, _ in present]

    b1 = ax.bar(x - w, acc, width=w, label="Exact Acc. (↑)", color="#2b6cb0")
    b2 = ax.bar(x, mf1, width=w, label="Macro F1 (↑)", color="#2f855a")
    b3 = ax.bar(x + w, fcr, width=w, label="FCR (↓)", color="#c53030")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Real Complex Images — Calibration & Table 6 Ablations (Held-Out Test Split)", pad=24)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)

    fig.tight_layout()
    out_path = assets_dir / "real_ablation_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_real_figures(results_json: Path = Path("results/real_complex_benchmark_results.json"), assets_dir: Path = Path("assets")) -> list[Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(results_json.read_text(encoding="utf-8"))
    return [
        plot_real_per_type_and_confusion(data, assets_dir),
        plot_real_r3_sweep(data, assets_dir),
        plot_real_ablations(data, assets_dir),
    ]


if __name__ == "__main__":
    for p in generate_real_figures():
        print(f"Generated: {p}")


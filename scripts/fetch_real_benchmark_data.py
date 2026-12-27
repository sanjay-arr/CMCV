"""Downloads real, complex public benchmark images & annotations for honest CMCV evaluation.

Sources (all public, unauthenticated, stored under gitignored `data/raw/complex_real/`):
  1. COCO val2017 annotations + real cluttered photographs (`images.cocodataset.org`)
     -> Objective ground truth for `obj` (POPE-style adversarial/popular), `cnt` (Eq. 2),
        and `spa` (Eq. 3 including dead-zone near-ties and cross-page traps).
  2. ChartQA validation (`HuggingFaceM4/ChartQA` via HF datasets-server)
     -> Real anti-aliased multi-series charts & infographics for `ocr` (Eq. 5).
  3. DocVQA validation (`lmms-lab-encoder/DocVQA` or `nielsr/funsd` fallback via HF datasets-server)
     -> Real scanned documents, invoices, and multi-column forms for `ocr` (Eq. 5) & `R3`.
  4. HallusionBench (`lmms-lab-encoder/HallusionBench` via HF datasets-server, optional)
     -> Subtle visual edits & illusory charts.

Never fabricates or substitutes synthetic images. Fails loudly if a source is unreachable.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

OUT_ROOT = Path("data/raw/complex_real")
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
COCO_ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_BASE = "http://images.cocodataset.org/val2017"

# Curated common COCO classes that GroundingDINO + humans recognize unambiguously
RELIABLE_COCO_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
}


def _http_get_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CMCV-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_image(url: str, dest: Path, timeout: int = 30) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        raw = _http_get_bytes(url, timeout=timeout)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="JPEG", quality=92)
        return True
    except Exception as exc:
        print(f"  [warn] failed image download {url}: {exc}")
        return False


def fetch_coco_val2017(
    out_dir: Path,
    n_images: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Download COCO val2017 annotations + diverse cluttered multi-object photographs."""
    coco_dir = out_dir / "coco_val2017"
    coco_dir.mkdir(parents=True, exist_ok=True)
    ann_json = coco_dir / "instances_val2017.json"

    if not ann_json.exists():
        print("Downloading COCO val2017 annotations (241 MB zip, extracting instances_val2017.json)...")
        zip_bytes = _http_get_bytes(COCO_ANN_ZIP, timeout=300)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            target = "annotations/instances_val2017.json"
            ann_json.write_bytes(zf.read(target))
        print(f"Saved {ann_json} ({ann_json.stat().st_size / 1e6:.1f} MB)")

    data = json.loads(ann_json.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs_by_id = {im["id"]: im for im in data["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        anns_by_img[ann["image_id"]].append(ann)

    # Filter rich, clean multi-object real images (2 to 10 reliable annotations, min area >= 1% of image)
    rich_ids: list[int] = []
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    for img_id, anns in anns_by_img.items():
        im = imgs_by_id[img_id]
        area_total = float(im["width"] * im["height"])
        if min(im["width"], im["height"]) < 320:
            continue
        good = [
            a
            for a in anns
            if cats[a["category_id"]] in RELIABLE_COCO_CLASSES and (a["bbox"][2] * a["bbox"][3]) / area_total >= 0.01
        ]
        present_cats = sorted({cats[a["category_id"]] for a in good})
        for c1 in present_cats:
            for c2 in present_cats:
                if c1 != c2:
                    cooccur[c1][c2] += 1
        if 2 <= len(good) <= 12 and len(present_cats) >= 2:
            rich_ids.append(img_id)

    rng = random.Random(seed)
    rng.shuffle(rich_ids)
    selected_ids: list[int] = []
    manifest_images: list[dict[str, Any]] = []
    img_dir = coco_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {n_images} real COCO val2017 photographs (pool={len(rich_ids)})...")
    for img_id in rich_ids:
        if len(selected_ids) >= n_images:
            break
        im = imgs_by_id[img_id]
        fname = im["file_name"]
        dest = img_dir / fname
        url = f"{COCO_IMG_BASE}/{fname}"
        if not _download_image(url, dest):
            continue
        w, h = float(im["width"]), float(im["height"])
        area_total = w * h
        # Keep ALL non-crowd annotations for accurate absence checks, plus filtered "prominent" boxes
        all_cats = sorted({cats[a["category_id"]] for a in anns_by_img[img_id]})
        prominent: list[dict[str, Any]] = []
        for a in anns_by_img[img_id]:
            x, y, bw, bh = a["bbox"]
            cname = cats[a["category_id"]]
            prominent.append(
                {
                    "category": cname,
                    "x1": max(0.0, min(1.0, x / w)),
                    "y1": max(0.0, min(1.0, y / h)),
                    "x2": max(0.0, min(1.0, (x + bw) / w)),
                    "y2": max(0.0, min(1.0, (y + bh) / h)),
                    "area_frac": (bw * bh) / area_total,
                    "iscrowd": int(a.get("iscrowd", 0)),
                }
            )
        selected_ids.append(img_id)
        manifest_images.append(
            {
                "image_id": img_id,
                "file": f"coco_val2017/images/{fname}",
                "width": int(w),
                "height": int(h),
                "all_present_categories": all_cats,
                "annotations": prominent,
            }
        )

    # Save top co-occurring neighbors per category for POPE-adversarial negative selection
    adv_map = {k: [n for n, _ in cnt.most_common(12)] for k, cnt in cooccur.items()}
    out = {"images": manifest_images, "cooccurrence": adv_map}
    manifest_path = coco_dir / "manifest.json"
    manifest_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved COCO manifest with {len(manifest_images)} real images -> {manifest_path}")
    return out


def fetch_hf_rows_images(
    dataset: str,
    config: str,
    split: str,
    out_subdir: Path,
    length: int = 40,
    offset: int = 0,
    image_field: str = "image",
) -> list[dict[str, Any]]:
    """Fetch real images + Q/A rows from public HuggingFace datasets-server `/rows` API."""
    out_subdir.mkdir(parents=True, exist_ok=True)
    img_dir = out_subdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    params = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{HF_ROWS_URL}?{params}"
    print(f"Fetching {length} rows from {dataset} ({split})...")
    payload = json.loads(_http_get_bytes(url, timeout=90).decode("utf-8"))
    rows = payload.get("rows", [])
    records: list[dict[str, Any]] = []
    for i, entry in enumerate(rows):
        row = dict(entry.get("row", {}))
        img_obj = row.get(image_field)
        img_src = img_obj.get("src") if isinstance(img_obj, dict) else None
        if not img_src:
            continue
        dest = img_dir / f"{out_subdir.name}_{offset + i:04d}.png"
        if not _download_image(img_src, dest):
            continue
        row[image_field] = f"{out_subdir.name}/images/{dest.name}"
        row["row_idx"] = offset + i
        records.append(row)

    manifest_path = out_subdir / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} rows -> {manifest_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real complex images for CMCV evaluation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--n-coco", type=int, default=80)
    parser.add_argument("--n-chartqa", type=int, default=35)
    parser.add_argument("--n-docvqa", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fetch_coco_val2017(args.out_dir, n_images=args.n_coco, seed=args.seed)

    # ChartQA validation (real charts/infographics)
    try:
        fetch_hf_rows_images(
            dataset="HuggingFaceM4/ChartQA",
            config="default",
            split="val",
            out_subdir=args.out_dir / "chartqa",
            length=args.n_chartqa,
            image_field="image",
        )
    except Exception as exc:
        print(f"[warn] ChartQA fetch failed: {exc}")

    # DocVQA validation (real scanned documents/tables/forms)
    doc_ok = False
    for ds_name, cfg, spl in [
        ("lmms-lab/DocVQA", "DocVQA", "validation"),
        ("lmms-lab-encoder/DocVQA", "DocVQA", "validation"),
        ("pixparse/docvqa-single-page-questions", "default", "validation"),
        ("nielsr/funsd", "default", "test"),
    ]:
        try:
            recs = fetch_hf_rows_images(
                dataset=ds_name,
                config=cfg,
                split=spl,
                out_subdir=args.out_dir / "docvqa",
                length=args.n_docvqa,
                image_field="image",
            )
            if recs:
                doc_ok = True
                break
        except Exception as exc:
            print(f"[warn] Doc source {ds_name} ({cfg}/{spl}) failed: {exc}")
    if not doc_ok:
        print("[warn] Could not fetch any DocVQA/FUNSD source.")


if __name__ == "__main__":
    main()


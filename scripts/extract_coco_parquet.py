"""Extract diverse real COCO val2017 photographs and exact annotations from HF parquet."""

from __future__ import annotations

import io
import json
import pathlib
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts.fetch_real_benchmark_data import RELIABLE_COCO_CLASSES


def main() -> None:
    root = pathlib.Path("data/raw/complex_real/coco_val2017")
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    readme = urllib.request.urlopen(
        "https://huggingface.co/datasets/detection-datasets/coco/raw/main/README.md", timeout=15
    ).read().decode("utf-8")
    m = re.search(r"names:\s*\n((?:\s+\d+:.*\n)+)", readme)
    id2name: dict[int, str] = {}
    if m:
        for line in m.group(1).splitlines():
            km = re.match(r"\s+(\d+):\s*(.+?)\s*$", line)
            if km:
                id2name[int(km.group(1))] = km.group(2).strip().strip("\"'")
    if len(id2name) != 80:
        matches = re.findall(r"-\s+name:\s*['\"]?([a-zA-Z0-9\s]+?)['\"]?\s*$", readme, re.M)
        if len(matches) == 80:
            id2name = {i: n.strip() for i, n in enumerate(matches)}
    if len(id2name) != 80:
        coco80 = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
        ]
        id2name = {i: n for i, n in enumerate(coco80)}
        print("Using standard 80-class COCO id mapping (will visually verify sample!).")
    else:
        print(f"Parsed {len(id2name)} classes from dataset README.")

    print("Sample map: 0=", id2name[0], "56=", id2name[56], "60=", id2name[60], "62=", id2name[62], "75=", id2name[75])

    tbl = pq.read_table(root / "val_0000.parquet")
    rows_data = []
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    for i in range(tbl.num_rows):
        w = int(tbl["width"][i].as_py())
        h = int(tbl["height"][i].as_py())
        if min(w, h) < 320:
            continue
        objs = tbl["objects"][i].as_py()
        cats_raw = objs["category"]
        bboxes = objs["bbox"]
        area_tot = float(w * h)
        all_cats = []
        prom_cats = set()
        anns = []
        for c_id, bb in zip(cats_raw, bboxes, strict=True):
            cname = id2name[int(c_id)]
            x1, y1, x2, y2 = bb
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            af = (bw * bh) / area_tot
            all_cats.append(cname)
            if cname in RELIABLE_COCO_CLASSES and af >= 0.015:
                prom_cats.add(cname)
            anns.append(
                {
                    "category": cname,
                    "x1": max(0.0, min(1.0, x1 / w)),
                    "y1": max(0.0, min(1.0, y1 / h)),
                    "x2": max(0.0, min(1.0, x2 / w)),
                    "y2": max(0.0, min(1.0, y2 / h)),
                    "area_frac": af,
                }
            )
        ps = sorted(prom_cats)
        for c1 in ps:
            for c2 in ps:
                if c1 != c2:
                    cooccur[c1][c2] += 1
        good_cnt = sum(1 for a in anns if a["category"] in RELIABLE_COCO_CLASSES and a["area_frac"] >= 0.015)
        if 2 <= good_cnt <= 10 and len(ps) >= 2:
            rows_data.append((i, int(tbl["image_id"][i].as_py()), w, h, sorted(set(all_cats)), anns))

    print("Rich multi-object candidate pool:", len(rows_data))
    rng = random.Random(42)
    rng.shuffle(rows_data)
    chosen = rows_data[:100]
    manifest_images = []
    for row_i, img_id, w, h, all_cats, anns in chosen:
        im_struct = tbl["image"][row_i].as_py()
        img = Image.open(io.BytesIO(im_struct["bytes"])).convert("RGB")
        fname = f"{img_id:012d}.jpg"
        img.save(img_dir / fname, format="JPEG", quality=92)
        manifest_images.append(
            {
                "image_id": img_id,
                "file": f"coco_val2017/images/{fname}",
                "width": w,
                "height": h,
                "all_present_categories": all_cats,
                "annotations": anns,
            }
        )

    adv_map = {k: [n for n, _ in cnt.most_common(12)] for k, cnt in cooccur.items()}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"images": manifest_images, "cooccurrence": adv_map}, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest_images)} real COCO val2017 images -> {manifest_path}")

    pq_path = root / "val_0000.parquet"
    if pq_path.exists():
        pq_path.unlink()
        print("Cleaned up temporary val_0000.parquet.")


if __name__ == "__main__":
    main()

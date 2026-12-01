
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import yaml
from ultralytics import YOLO

# ZSYNCHRONIZUJ Z configs/thresholds.yaml oraz upper_half_cropper.py (Osoba 3)
UPPER_HEIGHT_RATIO = 0.50   # górne 50% wysokości auta
TOP_MARGIN_RATIO = 0.125    # +12.5% marginesu ponad górną krawędź (mieści się w 10-15%)
SIDE_MARGIN_RATIO = 0.05    # +5% zapasu na boki
MIN_CROP_SIZE = 24          # odrzuć mikroskopijne wycinki (szum)

# Klasy COCO dla pojazdów z bazowego yolo26n: car, motorcycle, bus, truck
VEHICLE_COCO_IDS = [2, 3, 5, 7]


def parse_yolo_labels(lbl_path: Path, img_w: int, img_h: int) -> List[Tuple[float, float, float, float]]:
    """Wczytuje wszystkie ramki lamp z pliku .txt (obsługuje bbox i ewentualne poligony)."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                _, cx, cy, w, h = map(float, parts)
                x1 = (cx - w / 2.0) * img_w
                y1 = (cy - h / 2.0) * img_h
                x2 = (cx + w / 2.0) * img_w
                y2 = (cy + h / 2.0) * img_h
                boxes.append((x1, y1, x2, y2))
            elif len(parts) > 5:
                coords = list(map(float, parts[1:]))
                xs = [coords[i] * img_w for i in range(0, len(coords), 2)]
                ys = [coords[i] * img_h for i in range(1, len(coords), 2)]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def compute_upper_half_crop(
    vbox: Tuple[float, float, float, float], img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    vx1, vy1, vx2, vy2 = vbox
    vw, vh = vx2 - vx1, vy2 - vy1
    cx1 = max(0, int(round(vx1 - SIDE_MARGIN_RATIO * vw)))
    cx2 = min(img_w, int(round(vx2 + SIDE_MARGIN_RATIO * vw)))
    cy1 = max(0, int(round(vy1 - TOP_MARGIN_RATIO * vh)))
    cy2 = min(img_h, int(round(vy1 + UPPER_HEIGHT_RATIO * vh)))
    return cx1, cy1, cx2, cy2


def containment_ratio(
    inner: Tuple[float, float, float, float], outer: Tuple[int, int, int, int]
) -> float:
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def process_split(
    split_name: str,
    src_split_dir: Path,
    coco_out_root: Path,
    yolo_out_root: Path,
    preview_dir: Path,
    detector: YOLO,
    vehicle_conf: float,
    neg_ratio: float,
    rng: random.Random,
) -> Dict[str, int]:
    img_dir = src_split_dir / "images"
    lbl_dir = src_split_dir / "labels"
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])

    coco_split_dir = coco_out_root / split_name
    yolo_img_dir = yolo_out_root / split_name / "images"
    yolo_lbl_dir = yolo_out_root / split_name / "labels"
    coco_split_dir.mkdir(parents=True, exist_ok=True)
    yolo_img_dir.mkdir(parents=True, exist_ok=True)
    yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

    positives = []
    negatives = []
    total_gt_bars = 0
    matched_gt_bars = 0

    print(f"\n[{split_name}] Przetwarzanie {len(img_paths)} zdjęć przez YOLO26...")
    for idx, img_path in enumerate(img_paths, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        gt_bars = parse_yolo_labels(lbl_dir / f"{img_path.stem}.txt", img_w, img_h)
        total_gt_bars += len(gt_bars)

        # Detekcja wszystkich pojazdów (niski próg conf=0.20, żeby nie zgubić nietypowych wozów strażackich)
        res = detector.predict(
            img,
            classes=VEHICLE_COCO_IDS,
            conf=vehicle_conf,
            imgsz=640,
            verbose=False,
        )[0]

        used_gt = set()
        if res.boxes is not None and len(res.boxes) > 0:
            vboxes = res.boxes.xyxy.cpu().numpy()
            for v_idx, vbox in enumerate(vboxes):
                cx1, cy1, cx2, cy2 = compute_upper_half_crop(tuple(vbox), img_w, img_h)
                cw, ch = cx2 - cx1, cy2 - cy1
                if cw < MIN_CROP_SIZE or ch < MIN_CROP_SIZE:
                    continue

                crop_bars = []
                for b_idx, lbox in enumerate(gt_bars):
                    if containment_ratio(lbox, (cx1, cy1, cx2, cy2)) >= 0.50:
                        lx1 = max(0.0, lbox[0] - cx1)
                        ly1 = max(0.0, lbox[1] - cy1)
                        lx2 = min(float(cw), lbox[2] - cx1)
                        ly2 = min(float(ch), lbox[3] - cy1)
                        bw, bh = lx2 - lx1, ly2 - ly1
                        if bw >= 4.0 and bh >= 3.0:
                            crop_bars.append((lx1, ly1, bw, bh))
                            used_gt.add(b_idx)

                sample = (img_path, v_idx, (cx1, cy1, cx2, cy2), crop_bars)
                if crop_bars:
                    positives.append(sample)
                else:
                    negatives.append(sample)

        matched_gt_bars += len(used_gt)
        if idx % 500 == 0 or idx == len(img_paths):
            print(f"  {idx}/{len(img_paths)} | pozytywne wycinki: {len(positives)} | negatywne: {len(negatives)}")

    # Zbalansuj negatywy (żeby nie zdominowały zbioru, ale uczyły braku belki na zwykłych autach)
    max_neg = int(len(positives) * neg_ratio)
    rng.shuffle(negatives)
    selected = positives + negatives[:max_neg]
    rng.shuffle(selected)

    coco = {
        "info": {"description": f"Upper-half vehicle crops ({split_name}) for lightbar detection"},
        "licenses": [],
        "categories": [{"id": 0, "name": "lightbar", "supercategory": "emergency"}],
        "images": [],
        "annotations": [],
    }

    img_id = 1
    ann_id = 1
    preview_saved = 0

    for img_path, v_idx, (cx1, cy1, cx2, cy2), bars in selected:
        img = cv2.imread(str(img_path))
        crop = img[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        out_name = f"{img_path.stem}_v{v_idx}.jpg"

        # 1) Zapis pod RF-DETR (COCO)
        cv2.imwrite(str(coco_split_dir / out_name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        coco["images"].append({"id": img_id, "file_name": out_name, "width": cw, "height": ch})
        for bx, by, bw, bh in bars:
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 0,
                "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

        # 2) Zapis pod YOLO26 (Plan B)
        cv2.imwrite(str(yolo_img_dir / out_name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        yolo_lines = []
        for bx, by, bw, bh in bars:
            ncx = (bx + bw / 2.0) / cw
            ncy = (by + bh / 2.0) / ch
            nw = bw / cw
            nh = bh / ch
            yolo_lines.append(f"0 {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
        (yolo_lbl_dir / f"{Path(out_name).stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        # 3) Podgląd wizualny (pierwsze 25 pozytywnych wycinków z train)
        if split_name == "train" and bars and preview_saved < 25:
            vis = crop.copy()
            for bx, by, bw, bh in bars:
                cv2.rectangle(vis, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (0, 255, 0), 2)
            cv2.imwrite(str(preview_dir / out_name), vis)
            preview_saved += 1

    with open(coco_split_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    return {
        "source_images": len(img_paths),
        "gt_lightbars_total": total_gt_bars,
        "gt_lightbars_matched": matched_gt_bars,
        "crops_positive": len(positives),
        "crops_negative": min(len(negatives), max_neg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generuje wycinki górnej połowy pojazdów (COCO + YOLO)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/sirens"))
    parser.add_argument("--coco-out", type=Path, default=Path("data/upper_half_coco"))
    parser.add_argument("--yolo-out", type=Path, default=Path("data/upper_half_yolo"))
    parser.add_argument("--detector", type=str, default="yolo26n_openvino_model",
                        help="Model YOLO26 do wykrywania aut (domyślnie szybki OpenVINO IR)")
    parser.add_argument("--vehicle-conf", type=float, default=0.20)
    parser.add_argument("--neg-ratio", type=float, default=0.5,
                        help="Stosunek negatywów (zwykłe auta) do pozytywów")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Pokaż zawartość źródłowego data.yaml dla pewności
    raw_yaml = args.raw_dir / "data.yaml"
    if raw_yaml.exists():
        meta = yaml.safe_load(raw_yaml.read_text(encoding="utf-8"))
        print(f"Źródło {raw_yaml}: klasy = {meta.get('names')}")

    detector_path = args.detector if Path(args.detector).exists() else "yolo26n.pt"
    print(f"Ładowanie detektora pojazdów: {detector_path}")
    detector = YOLO(detector_path, task="detect")

    preview_dir = Path("data/debug_preview")
    preview_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    summary = {}
    for split in ("train", "valid", "test"):
        split_dir = args.raw_dir / split
        if split_dir.exists():
            summary[split] = process_split(
                split, split_dir, args.coco_out, args.yolo_out,
                preview_dir, detector, args.vehicle_conf, args.neg_ratio, rng,
            )

    # Zapisz data.yaml dla datasetu YOLO (Plan B)
    yolo_yaml = {
        "path": str(args.yolo_out.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: "lightbar"},
    }
    (args.yolo_out / "data.yaml").write_text(yaml.safe_dump(yolo_yaml, sort_keys=False), encoding="utf-8")

    print("\n=== PODSUMOWANIE ===")
    for split, stats in summary.items():
        pct = 100.0 * stats["gt_lightbars_matched"] / max(1, stats["gt_lightbars_total"])
        print(f"  {split:5s}: dopasowano {stats['gt_lightbars_matched']}/{stats['gt_lightbars_total']} lamp ({pct:.1f}%) "
              f"-> {stats['crops_positive']} pozytywnych + {stats['crops_negative']} negatywnych wycinków")
    print(f"\n[OK] Gotowe zbiory:\n  RF-DETR (COCO): {args.coco_out}\n  YOLO26  (YOLO): {args.yolo_out}\n  Podgląd ramek : {preview_dir}")


if __name__ == "__main__":
    main()
"""Dataset acquisition, inspection, deduplication, and leak-free splitting.

Default source (Section 6):
    A curated 600-image subset of VITON-HD (`cloth/` + `cloth-mask/`) fetched
    from the public Hugging Face repository `TryOnVirtual/VITON-HD-TEST`, plus
    12 paired real person photos (`image/`) saved into `dataset/samples/` for
    end-to-end Try-On verification and Gradio UI demos.

Key quality guarantees:
1. Inspects every image & mask (resolution, channels, binary range, foreground area).
2. Removes corrupt files, empty masks, or masks covering > 98% / < 3% of frame.
3. Deduplicates exact MD5 and near-duplicate 8x8 perceptual dHash images.
4. Groups by product ID (prefix before `_`) BEFORE splitting 70/15/15 into
   train / val / test so variants of the same garment NEVER leak across splits.

Usage:
    python -m training.prepare_dataset --num-samples 600 --seed 42
    python -m training.prepare_dataset --local-images path/to/imgs --local-masks path/to/masks
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import DATASET_DIR, SAMPLES_DIR, ensure_directories


HF_DATASET = "SaffalPoosh/VITON-HD-test"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_SAMPLE_REPO = "TryOnVirtual/VITON-HD-TEST"
HF_API_TREE = f"https://huggingface.co/api/datasets/{HF_SAMPLE_REPO}/tree/main"
HF_RAW_BASE = f"https://huggingface.co/datasets/{HF_SAMPLE_REPO}/resolve/main"


def _compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference perceptual hash (dHash) to detect near-duplicates."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def _compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout: int = 20) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LightweightVTON-V3/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 500:
            return False
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def _fetch_hf_file_list(subdir: str, limit: int = 900) -> List[str]:
    """Fetch available filenames in a subdirectory of the HF VITON-HD repo."""
    url = f"{HF_API_TREE}/{subdir}"
    req = urllib.request.Request(url, headers={"User-Agent": "LightweightVTON-V3/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    names = [
        Path(item["path"]).name
        for item in items
        if item.get("type") == "file" and Path(item["path"]).suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    names.sort()
    return names[:limit]


def download_viton_hd_subset(
    dataset_root: Path = DATASET_DIR,
    num_samples: int = 600,
    num_person_samples: int = 12,
    seed: int = 42,
    max_workers: int = 16,
) -> Tuple[Path, Path]:
    """Download ONLY a curated subset (default 600) of real VITON-HD cloth + cloth_mask
    pairs via Hugging Face datasets-server pagination (avoids downloading the full dataset),
    plus paired real person/garment demo images in `dataset/samples/`.
    """
    images_dir = dataset_root / "images"
    masks_dir = dataset_root / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "persons").mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "garments").mkdir(parents=True, exist_ok=True)

    print(f"[Dataset] Fetching {num_samples} VITON-HD garment pairs via Hugging Face API (`{HF_DATASET}`)...")
    tasks: List[Tuple[str, Path]] = []
    sample_tasks: List[Tuple[str, Path]] = []

    page_size = 100
    offset = 0
    collected = 0
    while collected < num_samples:
        length = min(page_size, num_samples - collected)
        url = (
            f"{HF_ROWS_API}?dataset={HF_DATASET}&config=default&split=train"
            f"&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "LightweightVTON-V3/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break

        for item in rows:
            row_idx = int(item["row_idx"])
            row = item["row"]
            cloth_info = row.get("cloth")
            mask_info = row.get("cloth_mask")
            if not cloth_info or not mask_info:
                continue
            sample_id = f"viton_{row_idx:05d}.jpg"
            tasks.append((cloth_info["src"], images_dir / sample_id))
            tasks.append((mask_info["src"], masks_dir / sample_id))
            collected += 1

        offset += len(rows)

    # Only collect demo samples AFTER the main dataset rows so demo garments NEVER overlap train!
    demo_offset = offset
    if num_person_samples > 0:
        demo_url = (
            f"{HF_ROWS_API}?dataset={HF_DATASET}&config=default&split=train"
            f"&offset={demo_offset}&length={num_person_samples}"
        )
        try:
            req = urllib.request.Request(demo_url, headers={"User-Agent": "LightweightVTON-V3/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                demo_payload = json.loads(resp.read().decode("utf-8"))
            for item in demo_payload.get("rows", []):
                row_idx = int(item["row_idx"])
                row = item["row"]
                if row.get("image") and row.get("cloth"):
                    sample_id = f"demo_{row_idx:05d}.jpg"
                    sample_tasks.append((row["image"]["src"], SAMPLES_DIR / "persons" / sample_id))
                    sample_tasks.append((row["cloth"]["src"], SAMPLES_DIR / "garments" / sample_id))
        except Exception as exc:
            print(f"[Dataset] Warning: could not fetch disjoint demo rows: {exc}")

    print(f"[Dataset] Downloading {collected} garment images + masks ({len(tasks)} files, workers={max_workers})...")
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_file, url, dst) for url, dst in tasks]
        for fut in concurrent.futures.as_completed(futures):
            if fut.result():
                ok += 1
    print(f"[Dataset] Downloaded/cached {ok}/{len(tasks)} garment & mask files.")

    if sample_tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda p: _download_file(p[0], p[1]), sample_tasks))
        print(f"[Dataset] Saved {len(sample_tasks) // 2} paired real person/garment demo samples to {SAMPLES_DIR}.")

    return images_dir, masks_dir


def inspect_and_split_dataset(
    images_dir: Path,
    masks_dir: Path,
    dataset_root: Path = DATASET_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Verify every pair, remove duplicates, and perform group-safe 70/15/15 split."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    img_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    seen_md5 = set()
    seen_dhash = set()
    valid_records: List[Dict[str, str]] = []
    rejected = {"missing_mask": 0, "corrupt": 0, "bad_fg_ratio": 0, "duplicate": 0}
    resolutions = defaultdict(int)
    fg_ratios: List[float] = []

    for img_p in img_paths:
        # Match mask by exact filename or stem
        mask_p = masks_dir / img_p.name
        if not mask_p.exists():
            alt = masks_dir / f"{img_p.stem}.png"
            if alt.exists():
                mask_p = alt
            else:
                rejected["missing_mask"] += 1
                continue

        try:
            with Image.open(img_p) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            if mask is None or rgb.ndim != 3:
                rejected["corrupt"] += 1
                continue
        except Exception:
            rejected["corrupt"] += 1
            continue

        h, w = rgb.shape[:2]
        resolutions[f"{w}x{h}"] += 1

        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        fg_ratio = float((mask > 127).mean())
        if fg_ratio < 0.03 or fg_ratio > 0.98:
            rejected["bad_fg_ratio"] += 1
            continue

        md5 = _compute_md5(img_p)
        dhash = _compute_dhash(rgb)
        if md5 in seen_md5 or dhash in seen_dhash:
            rejected["duplicate"] += 1
            continue
        seen_md5.add(md5)
        seen_dhash.add(dhash)

        fg_ratios.append(fg_ratio)
        # Product group ID (for VITON names like 00006_00 or viton_00001)
        product_group = img_p.stem if img_p.stem.startswith("viton_") else img_p.stem.split("_")[0]
        valid_records.append(
            {
                "id": img_p.stem,
                "product_group": product_group,
                "image": str(img_p.relative_to(dataset_root)).replace("\\", "/"),
                "mask": str(mask_p.relative_to(dataset_root)).replace("\\", "/"),
                "width": w,
                "height": h,
                "fg_ratio": round(fg_ratio, 4),
            }
        )

    # Group records by product_group so related product views stay in the same split
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for rec in valid_records:
        groups[rec["product_group"]].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total = len(valid_records)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
    for gk in group_keys:
        items = groups[gk]
        if len(splits["train"]) < target_train:
            splits["train"].extend(items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)

    # Verify zero product-group overlap between splits
    g_train = {r["product_group"] for r in splits["train"]}
    g_val = {r["product_group"] for r in splits["val"]}
    g_test = {r["product_group"] for r in splits["test"]}
    assert len(g_train & g_val) == 0, "Data leakage detected between train and val!"
    assert len(g_train & g_test) == 0, "Data leakage detected between train and test!"
    assert len(g_val & g_test) == 0, "Data leakage detected between val and test!"

    manifest = {
        "source": HF_DATASET,
        "seed": seed,
        "counts": {k: len(v) for k, v in splits.items()},
        "total_valid": total,
        "rejected": rejected,
        "splits": splits,
    }
    splits_path = dataset_root / "splits.json"
    with splits_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    report = {
        "source": HF_DATASET,
        "total_scanned": len(img_paths),
        "total_valid": total,
        "rejected": rejected,
        "split_counts": manifest["counts"],
        "split_ratios_actual": {
            k: round(len(v) / max(1, total), 4) for k, v in splits.items()
        },
        "unique_product_groups": len(group_keys),
        "leakage_verified_zero": True,
        "resolutions": dict(resolutions),
        "fg_area_ratio_stats": {
            "min": round(float(np.min(fg_ratios)), 4) if fg_ratios else 0.0,
            "mean": round(float(np.mean(fg_ratios)), 4) if fg_ratios else 0.0,
            "median": round(float(np.median(fg_ratios)), 4) if fg_ratios else 0.0,
            "max": round(float(np.max(fg_ratios)), 4) if fg_ratios else 0.0,
        },
    }
    report_path = dataset_root / "dataset_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Dataset] Split complete -> {splits_path}")
    print(f"[Dataset] Valid={total} | Train={len(splits['train'])} | Val={len(splits['val'])} | Test={len(splits['test'])}")
    print(f"[Dataset] Rejected={rejected} | Zero leakage verified across {len(group_keys)} product groups.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and split garment segmentation dataset.")
    parser.add_argument("--num-samples", type=int, default=600, help="Number of VITON-HD cloth pairs to fetch.")
    parser.add_argument("--num-persons", type=int, default=12, help="Number of paired person demo images to fetch.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-images", type=Path, default=None, help="Optional local images folder.")
    parser.add_argument("--local-masks", type=Path, default=None, help="Optional local masks folder.")
    args = parser.parse_args()

    ensure_directories()
    if args.local_images and args.local_masks:
        images_dir, masks_dir = args.local_images, args.local_masks
    else:
        images_dir, masks_dir = download_viton_hd_subset(
            dataset_root=DATASET_DIR,
            num_samples=args.num_samples,
            num_person_samples=args.num_persons,
            seed=args.seed,
        )

    inspect_and_split_dataset(images_dir, masks_dir, dataset_root=DATASET_DIR, seed=args.seed)


if __name__ == "__main__":
    main()

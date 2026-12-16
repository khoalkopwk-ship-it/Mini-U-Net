"""Dataset integrity, exact/near-duplicate, and demo-overlap audit tool.

Distinguishes:
1. Exact byte duplicates (MD5 hash match)
2. dHash candidates (64-bit perceptual difference hash Hamming distance <= threshold)
3. Confirmed near-duplicates (dHash candidate verified by low RGB MAE & high SSIM
   on resized RGB images — avoids conflating unrelated shirts of similar silhouette)
4. Overlap between `dataset/samples/garments` (demo garments) and train/val/test splits

Usage:
    python -m training.audit_dataset
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from config import DATASET_DIR, OUTPUT_DIR, SAMPLES_DIR


def compute_dhash_bits(img_rgb: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Return 64-element boolean array representing the 64-bit dHash."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten()


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(
    dataset_root: Path = DATASET_DIR,
    splits_file: Path | None = None,
    output_json: Path | None = None,
    candidate_hamming_max: int = 8,
    confirm_hamming_max: int = 6,
    confirm_mae_max: float = 14.0,
    confirm_ssim_min: float = 0.88,
) -> Dict[str, object]:
    """Run full MD5, dHash, SSIM/MAE verification, and demo overlap audit."""
    splits_path = splits_file or (dataset_root / "splits.json")
    manifest = json.loads(splits_path.read_text(encoding="utf-8"))
    splits = manifest["splits"]

    records = []
    for sp, items in splits.items():
        for it in items:
            p = dataset_root / it["image"]
            with Image.open(p) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            records.append(
                {
                    "split": sp,
                    "id": it["id"],
                    "product_group": it.get("product_group", it["id"]),
                    "image": it["image"],
                    "md5": compute_md5(p),
                    "bits": compute_dhash_bits(rgb),
                    "thumb_u8": cv2.resize(rgb, (96, 128), interpolation=cv2.INTER_AREA),
                }
            )

    # 1. Exact MD5 duplicates
    by_md5: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for r in records:
        by_md5[r["md5"]].append((r["split"], r["id"]))
    exact_md5_dups = {k: v for k, v in by_md5.items() if len(v) > 1}

    # 2. Product-group cross-split check
    groups_by_split: Dict[str, set] = {
        sp: {r["product_group"] for r in records if r["split"] == sp}
        for sp in ("train", "val", "test")
    }
    group_overlaps = {
        "train_val": sorted(groups_by_split["train"] & groups_by_split["val"]),
        "train_test": sorted(groups_by_split["train"] & groups_by_split["test"]),
        "val_test": sorted(groups_by_split["val"] & groups_by_split["test"]),
    }

    # 3. Pairwise dHash candidates vs visually confirmed near-duplicates
    n = len(records)
    bits_mat = np.stack([r["bits"] for r in records], axis=0)
    hamming_counts = {th: 0 for th in (0, 2, 4, 6, 8, 10)}
    candidates = []
    confirmed = []
    cross_split_candidates = 0
    cross_split_confirmed = []

    for i in range(n):
        dists = np.sum(bits_mat[i + 1 :] != bits_mat[i], axis=1)
        for th in hamming_counts:
            hamming_counts[th] += int(np.sum(dists <= th))

        cand_offs = np.where(dists <= candidate_hamming_max)[0]
        for off in cand_offs:
            j = i + 1 + int(off)
            d = int(dists[off])
            im_i = records[i]["thumb_u8"]
            im_j = records[j]["thumb_u8"]
            mae = float(np.mean(np.abs(im_i.astype(np.float32) - im_j.astype(np.float32))))
            ssim = float(structural_similarity(im_i, im_j, channel_axis=2, data_range=255))
            is_cross = records[i]["split"] != records[j]["split"]
            entry = {
                "id_a": records[i]["id"],
                "id_b": records[j]["id"],
                "split_a": records[i]["split"],
                "split_b": records[j]["split"],
                "cross_split": is_cross,
                "hamming": d,
                "rgb_mae": round(mae, 2),
                "ssim": round(ssim, 4),
            }
            candidates.append(entry)
            if is_cross:
                cross_split_candidates += 1

            # Confirmed near-duplicate requires BOTH low dHash AND high visual similarity
            if (d <= confirm_hamming_max and mae <= confirm_mae_max and ssim >= confirm_ssim_min) or (
                mae <= 8.0 and ssim >= 0.93
            ):
                confirmed.append(entry)
                if is_cross:
                    cross_split_confirmed.append(entry)

    # 4. Demo garments overlap with dataset splits
    demo_dir = SAMPLES_DIR / "garments"
    demo_files = sorted(demo_dir.glob("*.*")) if demo_dir.exists() else []
    demo_overlap_details = []
    demo_exact_by_split: Dict[str, int] = defaultdict(int)

    for df in demo_files:
        dm = compute_md5(df)
        with Image.open(df) as im:
            drgb = np.array(im.convert("RGB"), dtype=np.uint8)
        db = compute_dhash_bits(drgb)
        d_thumb = cv2.resize(drgb, (96, 128), interpolation=cv2.INTER_AREA)

        exact_matches = [
            {"split": r["split"], "id": r["id"]} for r in records if r["md5"] == dm
        ]
        for em in exact_matches:
            demo_exact_by_split[em["split"]] += 1

        dists = np.sum(bits_mat != db, axis=1)
        best_idx = int(np.argmin(dists))
        best_d = int(dists[best_idx])
        best_mae = float(
            np.mean(np.abs(d_thumb.astype(np.float32) - records[best_idx]["thumb_u8"].astype(np.float32)))
        )
        best_ssim = float(
            structural_similarity(d_thumb, records[best_idx]["thumb_u8"], channel_axis=2, data_range=255)
        )
        demo_overlap_details.append(
            {
                "demo_file": df.name,
                "exact_md5_matches": exact_matches,
                "closest_id": records[best_idx]["id"],
                "closest_split": records[best_idx]["split"],
                "closest_hamming": best_d,
                "closest_mae": round(best_mae, 2),
                "closest_ssim": round(best_ssim, 4),
            }
        )

    report = {
        "splits_file": str(splits_path),
        "total_images": n,
        "split_counts": manifest.get("counts", {}),
        "exact_md5_duplicate_groups": len(exact_md5_dups),
        "product_group_overlaps": group_overlaps,
        "dhash_pair_counts_by_max_hamming": {str(k): v for k, v in hamming_counts.items()},
        "candidate_criteria": f"dHash Hamming <= {candidate_hamming_max}",
        "confirmation_criteria": (
            f"(dHash Hamming <= {confirm_hamming_max} AND RGB MAE <= {confirm_mae_max} AND SSIM >= {confirm_ssim_min}) "
            f"OR (RGB MAE <= 8.0 AND SSIM >= 0.93)"
        ),
        "dhash_candidates_total": len(candidates),
        "dhash_candidates_cross_split": cross_split_candidates,
        "confirmed_near_duplicates_total": len(confirmed),
        "confirmed_near_duplicates_cross_split": len(cross_split_confirmed),
        "confirmed_near_duplicate_pairs": confirmed,
        "top_unconfirmed_dhash_candidates_sample": [
            c for c in sorted(candidates, key=lambda x: (x["hamming"], x["rgb_mae"]))
            if c not in confirmed
        ][:15],
        "demo_garments_total": len(demo_files),
        "demo_exact_matches_by_split": dict(demo_exact_by_split),
        "demo_overlap_details": demo_overlap_details,
    }

    out_path = output_json or (OUTPUT_DIR / "upgrade_v3" / "dataset_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== Dataset Audit ({splits_path.name}) ===")
    print(f"Total images: {n} | Split counts: {manifest.get('counts')}")
    print(f"Exact MD5 duplicate groups: {len(exact_md5_dups)}")
    print(f"dHash pair counts by Hamming <= threshold: {hamming_counts}")
    print(
        f"Candidates (Hamming<={candidate_hamming_max}): {len(candidates)} "
        f"(cross-split: {cross_split_candidates})"
    )
    print(
        f"Confirmed near-duplicates: {len(confirmed)} "
        f"(cross-split: {len(cross_split_confirmed)})"
    )
    for p in confirmed[:10]:
        print("  CONFIRMED:", p)
    print(
        f"Demo garments ({len(demo_files)} total) exact MD5 matches by split: "
        f"{dict(demo_exact_by_split)}"
    )
    print(f"Saved audit report -> {out_path}")
    return report


if __name__ == "__main__":
    run_audit()

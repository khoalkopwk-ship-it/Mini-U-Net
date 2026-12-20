"""Automatic discovery and classification of sample images for the Gradio UI."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List

from config import SAMPLES_DIR

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
GARMENT_CATEGORIES: Dict[str, str] = {
    "shirt": "Áo",
    "pants": "Quần dài",
    "shorts": "Quần ngắn",
    "skirt": "Chân váy",
    "short_dress": "Đầm ngắn",
    "long_dress": "Đầm dài",
}
GARMENT_TYPE_CATEGORIES: Dict[str, str] = {
    "sleeveless": "shirt",
    "short_sleeve": "shirt",
    "long_sleeve": "shirt",
    "dress": "long_dress",
}


def garment_category_for_type(garment_type: str) -> str:
    return GARMENT_TYPE_CATEGORIES.get(garment_type, garment_type)


def _normalized_words(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold().replace("đ", "d"))
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def classify_garment(path: Path, root: Path | None = None) -> str:
    """Infer a garment category from its filename or category-named parent folder."""
    relative = path if root is None else path.relative_to(root)
    text = _normalized_words(" ".join((relative.stem, *relative.parts[:-1])))
    tokens = set(text.split())

    if (
        {"quan", "ngan"} <= tokens
        or "quanngan" in tokens
        or {"short", "pants"} <= tokens
        or {"short", "trousers"} <= tokens
        or "shorts" in tokens
    ):
        return "shorts"
    if {"dam", "ngan"} <= tokens or "damngan" in tokens or {"short", "dress"} <= tokens:
        return "short_dress"
    if "vay" in tokens or "skirt" in tokens:
        return "skirt"
    if "quan" in tokens or "pants" in tokens or "trousers" in tokens or "jeans" in tokens:
        return "pants"
    if "dam" in tokens or "dress" in tokens:
        return "long_dress"
    return "shirt"


def _image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path.relative_to(directory)).casefold(),
    )


def collect_person_examples() -> List[str]:
    return [str(path) for path in _image_files(SAMPLES_DIR / "persons")]


def collect_garment_examples(category: str | None = None) -> List[str]:
    directory = SAMPLES_DIR / "garments"
    files = _image_files(directory)
    if category is not None:
        files = [path for path in files if classify_garment(path, directory) == category]
    return [str(path) for path in files]

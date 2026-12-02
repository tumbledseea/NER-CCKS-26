from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_tasks(rows: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    task1, task2 = [], []
    for row in rows:
        if "passage" in row:
            task1.append(row)
        elif "media_paths" in row:
            task2.append(row)
    return task1, task2


def load_image(media_url: str, cache_dir: str | Path | None = None, max_side: int | None = None) -> Image.Image:
    from PIL import Image, UnidentifiedImageError

    if cache_dir:
        local_path = _cached_media_path(media_url, cache_dir)
        if not local_path.exists():
            _download_media(media_url, local_path)
        try:
            return _resize_image(Image.open(local_path).convert("RGB"), max_side)
        except (UnidentifiedImageError, OSError):
            local_path.unlink(missing_ok=True)
            _download_media(media_url, local_path)
            try:
                return _resize_image(Image.open(local_path).convert("RGB"), max_side)
            except (UnidentifiedImageError, OSError) as exc:
                raise RuntimeError(f"failed to load image after redownload: {media_url} -> {local_path}") from exc

    with urlopen(media_url, timeout=30) as response:
        return _resize_image(Image.open(response).convert("RGB"), max_side)


def _download_media(media_url: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(media_url, timeout=30) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty media download: {media_url}")
    local_path.write_bytes(payload)


def _resize_image(image: Image.Image, max_side: int | None) -> Image.Image:
    from PIL import Image

    if not max_side or max_side <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _cached_media_path(media_url: str, cache_dir: str | Path) -> Path:
    suffix = Path(media_url.split("?", 1)[0]).suffix or ".jpg"
    stem = media_url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0]
    if not stem:
        stem = str(abs(hash(media_url))) + suffix
    if not Path(stem).suffix:
        stem += suffix
    return Path(cache_dir) / stem

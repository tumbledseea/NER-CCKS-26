from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from io_utils import _cached_media_path, _download_media, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Travel test images into local media cache.")
    parser.add_argument("--input_file", default="tianchi/travel/test_a.jsonl")
    parser.add_argument("--media_cache_dir", default="tianchi/travel/data/media_cache")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Redownload even if a valid cached image exists.")
    parser.add_argument("--placeholder_on_fail", action="store_true", help="Write a neutral placeholder image when the source image cannot be downloaded.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [row for row in read_jsonl(args.input_file) if row.get("media_paths")]
    if args.limit:
        rows = rows[: args.limit]

    cache_dir = Path(args.media_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ok = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as executor:
        futures = {
            executor.submit(download_one, str(row["media_paths"]), cache_dir, args.force, args.placeholder_on_fail): row
            for row in rows
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                status, path = future.result()
            except Exception as exc:
                failed += 1
                print(f"[{index}/{len(rows)}] failed {row.get('id')} {row.get('media_paths')}: {exc}")
                continue

            if status == "skipped":
                skipped += 1
            else:
                ok += 1
            print(f"[{index}/{len(rows)}] {status} {row.get('id')} -> {path}")

    print(f"done total={len(rows)} downloaded={ok} skipped={skipped} failed={failed}")
    if failed:
        raise SystemExit(1)


def download_one(media_url: str, cache_dir: Path, force: bool, placeholder_on_fail: bool) -> tuple[str, Path]:
    local_path = _cached_media_path(media_url, cache_dir)
    if local_path.exists() and not force and _is_valid_image(local_path):
        return "skipped", local_path

    local_path.unlink(missing_ok=True)
    try:
        _download_media(media_url, local_path)
    except Exception:
        if not placeholder_on_fail:
            raise
        _write_placeholder(local_path)
        return "placeholder", local_path

    if _is_valid_image(local_path):
        return "downloaded", local_path

    if placeholder_on_fail:
        local_path.unlink(missing_ok=True)
        _write_placeholder(local_path)
        return "placeholder", local_path

    local_path.unlink(missing_ok=True)
    raise RuntimeError(f"downloaded file is not a valid image: {local_path}")


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def _write_placeholder(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (768, 768), color=(224, 224, 224))
    image.save(path)


if __name__ == "__main__":
    main()

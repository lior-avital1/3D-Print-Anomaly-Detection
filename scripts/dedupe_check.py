"""
Find duplicate / near-duplicate images with a perceptual hash (dHash).
Robust to resizing, re-compression and small brightness changes, so it also
catches the same photo re-exported by a different Roboflow/Kaggle user.

Two modes:

1) New source vs. what we already have  (run BEFORE every import)
       python dedupe_check.py REF_DIR --new NEW_DIR --out dupes.txt
   Writes the paths of images in NEW_DIR that already exist in REF_DIR.
   Pass that file to the importer with --exclude dupes.txt.

2) Inside an existing dataset  (finds train/val/test leakage)
       python dedupe_check.py CLS_DIR --out internal_dupes.txt
   Lists groups of near-identical images; flags groups that span splits.

3) Inside a new source, before importing it  (near-identical frames of one video)
       python dedupe_check.py NEW_DIR --out groups.txt --drop-list drop.txt
   Same as (2), and also writes drop.txt: the absolute paths of every image in a
   group except the first, ready for the importer's --exclude.

Options:
    --threshold 5   max differing bits out of 64 (0 = identical, 5 = default)
    --cache FILE    remember hashes between runs (keyed by path, size, mtime):
                    a re-run only reads images that are new or changed
    --workers 16    parallel readers (reading from Google Drive is I/O bound)

Only needs Pillow and numpy.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # some sources contain very large real photos

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(path: Path) -> int | None:
    try:
        with Image.open(path) as im:
            im.draft("L", (64, 64))  # JPEG: decode at reduced size, much faster
            g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    except Exception as e:
        print(f"  ! cannot read {path}: {e}")
        return None
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hash_dir(root: Path, cache: dict, workers: int):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)

    def key(p):
        st = p.stat()
        return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"

    keys = [key(p) for p in files]
    todo = [(p, k) for p, k in zip(files, keys) if k not in cache]
    print(f"{root}: {len(files)} images, {len(files) - len(todo)} cached, hashing {len(todo)} ...")
    with ThreadPoolExecutor(workers) as ex:
        for i, ((p, k), h) in enumerate(zip(todo, ex.map(lambda t: dhash(t[0]), todo)), 1):
            if h is not None:
                cache[k] = h
            if i % 1000 == 0:
                print(f"  {i}/{len(todo)}")
    paths = [p for p, k in zip(files, keys) if k in cache]
    hashes = np.array([cache[k] for k in keys if k in cache], dtype=np.uint64)
    return paths, hashes


def load_cache(path):
    if path and path.exists():
        return {k: int(v) for k, v in json.loads(path.read_text()).items()}
    return {}


def save_cache(path, cache):
    if path:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: str(v) for k, v in cache.items()}))
        os.replace(tmp, path)


def distances(h: np.uint64, arr: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8)
    return POPCOUNT[x].sum(axis=1)


def split_of(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    return parts[0] if parts and parts[0] in {"train", "val", "test"} else "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path, help="dataset we already have (e.g. classification/)")
    ap.add_argument("--new", type=Path, help="new source to check against ref")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--cache", type=Path, help="JSON file to keep hashes between runs")
    ap.add_argument("--drop-list", type=Path,
                    help="internal mode: write paths of all but one image per duplicate group")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    cache = load_cache(args.cache)
    ref_paths, ref_h = hash_dir(args.ref, cache, args.workers)

    if args.new:
        new_paths, new_h = hash_dir(args.new, cache, args.workers)
        save_cache(args.cache, cache)
        dupes = []
        for p, h in zip(new_paths, new_h):
            d = distances(h, ref_h)
            j = int(d.argmin()) if len(d) else -1
            if j >= 0 and d[j] <= args.threshold:
                dupes.append((p, ref_paths[j], int(d[j])))
        args.out.write_text("".join(f"{p}\n" for p, _, _ in dupes))
        print(f"\n{len(dupes)} of {len(new_paths)} new images already exist "
              f"({100 * len(dupes) / max(len(new_paths), 1):.1f}%).")
        for p, r, d in dupes[:10]:
            print(f"  {p.name}  ~  {r.relative_to(args.ref)}  (diff {d})")
        if len(dupes) > 10:
            print("  ...")
        print(f"List written to {args.out} -> pass it to the importer with --exclude")
        return

    save_cache(args.cache, cache)

    # internal mode: group near-identical images
    seen = np.zeros(len(ref_h), dtype=bool)
    groups = []
    for i in range(len(ref_h)):
        if seen[i]:
            continue
        idx = np.nonzero(distances(ref_h[i], ref_h) <= args.threshold)[0]
        idx = [k for k in idx if not seen[k]]
        seen[idx] = True
        if len(idx) > 1:
            groups.append(idx)

    leaks = [g for g in groups if len({split_of(ref_paths[k], args.ref) for k in g}) > 1]
    with open(args.out, "w") as f:
        for g in groups:
            splits = {split_of(ref_paths[k], args.ref) for k in g}
            f.write(("LEAK " if len(splits) > 1 else "") + " | ".join(
                str(ref_paths[k].relative_to(args.ref)) for k in g) + "\n")
    if args.drop_list:
        drop = [str(ref_paths[k].resolve()) for g in groups for k in sorted(g)[1:]]
        args.drop_list.write_text("".join(f"{d}\n" for d in drop))
        print(f"{len(drop)} redundant images listed in {args.drop_list}")
    extra = sum(len(g) - 1 for g in groups)
    print(f"\n{len(groups)} groups of duplicates ({extra} redundant images).")
    print(f"{len(leaks)} groups span more than one split (train/val/test leakage).")
    print(f"Details in {args.out}")


if __name__ == "__main__":
    main()

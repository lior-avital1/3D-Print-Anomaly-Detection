"""
Import an image-classification dataset organised as one folder per class into
the shared classification dataset:

    out/
      train/<class>/  val/<class>/  test/<class>/
      manifest.csv

Accepted source layouts:
    src/<class>/*.jpg                       (e.g. Kaggle, our YouTube frames)
    src/{train,valid,test}/<class>/*.jpg    (e.g. a Roboflow classification export;
                                             the source's own split is ignored and
                                             all its images are pooled per class)

What it does:
  * renames classes with --map (e.g. ok=normal), drops classes with --skip
  * drops images listed in --exclude files (from dedupe_check.py)
  * optional caps: --max-per-group (e.g. frames per video), --max-per-class
  * splits each class into train/val/test (default 80/10/10, fixed seed).
    With --group-by-prefix the split is by group (e.g. by video), so frames of
    one video never end up in both train and test.
    --split 1 0 0 sends everything to train.
  * prefixes every file with --source so names from different datasets never
    collide, and appends one row per image to out/manifest.csv
  * refuses to import the same --source twice

Group of a file (with --group-by-prefix): the file name up to its last "_",
so  "8x34MDZQ_7A_0012.jpg" -> "8x34MDZQ_7A".

Usage:
    python import_class_folders.py SRC OUT --source NAME
        [--map old=new ...] [--skip CLASS ...] [--exclude FILE ...]
        [--group-by-prefix] [--max-per-group N] [--max-per-class N]
        [--split 0.8 0.1 0.1] [--seed 42] [--dry-run]
"""

import argparse
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
SOURCE_SPLIT_NAMES = {"train", "valid", "val", "test"}


def parse_map(items):
    m = {}
    for it in items:
        if "=" not in it:
            sys.exit(f"--map expects old=new, got '{it}'")
        old, new = it.split("=", 1)
        m[old.strip()] = new.strip()
    return m


def already_imported(manifest: Path, source: str) -> bool:
    if not manifest.exists():
        return False
    with open(manifest, newline="") as f:
        return any(row.get("source_dataset") == source for row in csv.DictReader(f))


def class_dirs(src: Path):
    """Return {class_name: [dirs]} for both supported layouts."""
    top = sorted(d for d in src.iterdir() if d.is_dir())
    if top and all(d.name.lower() in SOURCE_SPLIT_NAMES for d in top):
        out = defaultdict(list)
        for split_dir in top:
            for d in sorted(x for x in split_dir.iterdir() if x.is_dir()):
                out[d.name].append(d)
        print(f"layout: {src.name}/{{{','.join(d.name for d in top)}}}/<class> "
              "(source split ignored, images pooled per class)")
        return dict(out)
    return {d.name: [d] for d in top}


def group_of(p: Path) -> str:
    stem = p.stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def split_by_group(imgs, fractions, rng):
    """Assign whole groups to splits so image counts approach the fractions."""
    groups = defaultdict(list)
    for p in imgs:
        groups[group_of(p)].append(p)
    keys = sorted(groups)
    rng.shuffle(keys)
    total = len(imgs)
    target = [f * total for f in fractions]
    count = [0, 0, 0]
    assign = {}
    # val and test first, so they get at least one group each when requested
    for i in (2, 1):
        while keys and target[i] > 0 and count[i] < target[i]:
            k = keys.pop()
            assign[k] = i
            count[i] += len(groups[k])
    for k in keys:
        assign[k] = 0
        count[0] += len(groups[k])
    out = []
    for k, files in groups.items():
        out += [(p, SPLITS[assign[k]]) for p in files]
    n_groups = Counter(assign.values())
    return out, {SPLITS[i]: n_groups.get(i, 0) for i in range(3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", required=True, help="short name of this dataset")
    ap.add_argument("--map", action="append", default=[], help="rename a class: old=new")
    ap.add_argument("--skip", action="append", default=[], help="source class to leave out")
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="text file of image paths to skip (repeatable)")
    ap.add_argument("--group-by-prefix", action="store_true",
                    help="split by group (file name up to the last '_'), e.g. by video")
    ap.add_argument("--max-per-group", type=int, help="random cap on images per group")
    ap.add_argument("--max-per-class", type=int, help="random cap on images per class")
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if abs(sum(args.split) - 1) > 1e-6:
        sys.exit("--split fractions must sum to 1")
    rename = parse_map(args.map)
    manifest = args.out / "manifest.csv"
    if already_imported(manifest, args.source):
        sys.exit(f"'{args.source}' is already in {manifest}. Use a different --source "
                 "or remove the old rows/files first.")

    dirs = class_dirs(args.src)
    if not dirs:
        sys.exit(f"No class folders found in {args.src}")
    unknown = (set(rename) | set(args.skip)) - set(dirs)
    if unknown:
        sys.exit(f"--map/--skip refer to classes that don't exist: {sorted(unknown)}. "
                 f"Classes found: {sorted(dirs)}")

    excluded = set()
    for f in args.exclude:
        if f.exists():
            excluded |= {str(Path(l.strip()).resolve()) for l in f.read_text().splitlines() if l.strip()}

    rng = random.Random(args.seed)
    plan = []  # (src_path, split, class)
    notes = defaultdict(list)
    for name, ds in sorted(dirs.items()):
        if name in args.skip:
            print(f"skipping class '{name}'")
            continue
        cls = rename.get(name, name)
        imgs = sorted(p for d in ds for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
        n_all = len(imgs)
        imgs = [p for p in imgs if str(p.resolve()) not in excluded]
        if n_all != len(imgs):
            notes[cls].append(f"{n_all - len(imgs)} excluded")

        if args.max_per_group:
            groups = defaultdict(list)
            for p in imgs:
                groups[group_of(p)].append(p)
            capped = []
            for k in sorted(groups):
                g = groups[k]
                capped += rng.sample(g, args.max_per_group) if len(g) > args.max_per_group else g
            if len(capped) != len(imgs):
                notes[cls].append(f"{len(imgs) - len(capped)} over --max-per-group")
            imgs = sorted(capped)

        if args.max_per_class and len(imgs) > args.max_per_class:
            notes[cls].append(f"{len(imgs) - args.max_per_class} over --max-per-class")
            imgs = sorted(rng.sample(imgs, args.max_per_class))

        if args.group_by_prefix:
            assigned, n_groups = split_by_group(imgs, args.split, rng)
            notes[cls].append("groups " + "/".join(f"{n_groups[s]}" for s in SPLITS)
                              + " (train/val/test)")
        else:
            rng.shuffle(imgs)
            n_train = round(len(imgs) * args.split[0])
            n_val = round(len(imgs) * args.split[1])
            assigned = [(p, "train" if i < n_train else "val" if i < n_train + n_val else "test")
                        for i, p in enumerate(imgs)]
        plan += [(p, s, cls) for p, s in assigned]

    stats = defaultdict(Counter)
    for _, split, cls in plan:
        stats[split][cls] += 1
    classes = sorted({c for _, _, c in plan})
    w = max([14] + [len(c) + 2 for c in classes])
    print(f"\nSource '{args.source}': {len(plan)} images\n")
    print(f"{'split':<8}" + "".join(f"{c:>{w}}" for c in classes))
    for s in SPLITS:
        print(f"{s:<8}" + "".join(f"{stats[s][c]:>{w}}" for c in classes))
    for cls in classes:
        if notes[cls]:
            print(f"  {cls}: " + "; ".join(notes[cls]))

    existing = set()
    for s in SPLITS:
        if (args.out / s).is_dir():
            existing |= {d.name for d in (args.out / s).iterdir() if d.is_dir()}
    new_classes = set(classes) - existing
    if existing and new_classes:
        print(f"\nNOTE: new classes not in the existing dataset: {sorted(new_classes)}")

    if args.dry_run:
        print("\n(dry run — nothing copied)")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    write_header = not manifest.exists()
    with open(manifest, "a", newline="") as f:
        w_csv = csv.writer(f)
        if write_header:
            w_csv.writerow(["file", "split", "class", "source_dataset", "original_path"])
        for p, split, cls in plan:
            dst_dir = args.out / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{args.source}__{p.name}"
            k = 1
            while dst.exists():
                dst = dst_dir / f"{args.source}__{p.stem}_{k}{p.suffix}"
                k += 1
            shutil.copy2(p, dst)
            w_csv.writerow([str(dst.relative_to(args.out)), split, cls, args.source,
                            str(p.relative_to(args.src))])
    print(f"\nCopied into {args.out} and appended to {manifest.name}")


if __name__ == "__main__":
    main()

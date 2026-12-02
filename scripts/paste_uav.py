#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UAV-only transparent-PNG compositing with split-specific foreground pools.

The original compositing, background selection, geometry and label-writing
logic are retained. The added foreground manifest assigns each independent
source group to exactly one of train/val/test.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from aimt_config import DEFAULT_PROJECT_DIR, add_common_args, apply_stage_config


SPLITS = ("train", "val", "test")
CLASS_NAMES = {0: "airplane", 1: "bird", 2: "drone", 3: "helicopter"}
DRONE_CLASS_ID = 2
SEED = 42
VARIATIONS_PER_BACKGROUND = 3
MAX_DRONES_PER_IMAGE = 2
EXPECTED_COUNTS = None
SELECTION_TARGET_COUNTS = None
RESERVE_FRACTION = 0.10
COMPOSITE_FRACTION = 0.40
BACKGROUND_CATEGORIES = ["airplane", "bird", "helicopter"]
SCALE_RANGE = (0.015, 0.08)
ROTATION_RANGE = (-15.0, 15.0)
PLACEMENT_ATTEMPTS = 20
MAX_IOU_BETWEEN_INSERTED = 0.02
FOREGROUND_SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def save_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Cannot encode PNG: {path}")
    buffer.tofile(str(path))


def normalized_labels(path):
    result = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label at {path}:{i}")
        cls = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        if cls not in CLASS_NAMES or not np.isfinite(vals).all():
            raise ValueError(f"Invalid class or coordinates at {path}:{i}")
        cx, cy, bw, bh = vals
        if bw <= 0 or bh <= 0 or min(cx - bw / 2, cy - bh / 2) < -1e-6 or max(cx + bw / 2, cy + bh / 2) > 1 + 1e-6:
            raise ValueError(f"Invalid bounding box at {path}:{i}")
        result.append((cls, cx, cy, bw, bh))
    return result


def label_lines(boxes):
    return [f"{cls} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}" for cls, cx, cy, bw, bh in boxes]


def ensure_alpha(image):
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("UAV foreground must be RGB or RGBA PNG")
    if image.shape[2] == 4:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, alpha = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    return np.dstack((image, alpha))


def check_overlap(box, boxes):
    x1, y1, w1, h1 = box
    for x2, y2, w2, h2 in boxes:
        ix1, iy1 = max(x1, x2), max(y1, y2)
        ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            if inter / (w1 * h1 + w2 * h2 - inter) > MAX_IOU_BETWEEN_INSERTED:
                return True
    return False


def add_one(bg, source, placed, rng):
    """Retain the supplied scale, position, rotation and alpha blending."""
    h, w = bg.shape[:2]
    for _ in range(PLACEMENT_ATTEMPTS):
        nw = max(1, int(w * rng.uniform(*SCALE_RANGE)))
        nh = max(1, int(nw * source.shape[0] / source.shape[1]))
        if nw > w or nh > int(h * 0.6):
            continue
        x = rng.randint(0, w - nw)
        y = rng.randint(0, int(h * 0.6) - nh)
        if check_overlap((x, y, nw, nh), placed):
            continue
        fg = cv2.resize(source, (nw, nh), interpolation=cv2.INTER_AREA)
        matrix = cv2.getRotationMatrix2D((nw // 2, nh // 2), rng.uniform(*ROTATION_RANGE), 1.0)
        fg = cv2.warpAffine(
            fg, matrix, (nw, nh), borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        sky = np.mean(bg[10:min(30, h), 10:min(30, w)], axis=(0, 1)) if min(h, w) > 10 else np.mean(bg, axis=(0, 1))
        strength = rng.uniform(0.15, 0.35)
        fg[:, :, :3] = np.clip(fg[:, :, :3] * (1 - strength) + sky * strength, 0, 255).astype(np.uint8)
        if rng.random() < 0.6:
            fg[:, :, :3] = cv2.GaussianBlur(fg[:, :, :3], (3, 3), 0)
        alpha = fg[:, :, 3:4].astype(np.float32) / 255.0
        if np.count_nonzero(alpha) == 0:
            continue
        roi = bg[y:y + nh, x:x + nw].astype(np.float32)
        bg[y:y + nh, x:x + nw] = np.clip(fg[:, :, :3] * alpha + roi * (1 - alpha), 0, 255).astype(np.uint8)
        placed.append((x, y, nw, nh))
        return (DRONE_CLASS_ID, (x + nw / 2) / w, (y + nh / 2) / h, nw / w, nh / h)
    return None


def make_record(image_id, split, kind, video_id, image_path, label_path, boxes, n_added, cutouts=""):
    counts = Counter(CLASS_NAMES[box[0]] for box in boxes)
    return dict(
        image_id=image_id, split=split, sample_type=kind,
        background_video_id=video_id, image_path=image_path,
        label_path=label_path, object_count=len(boxes),
        added_object_count=n_added, cutout_files=cutouts,
        airplane_count=counts["airplane"], bird_count=counts["bird"],
        drone_count=counts["drone"], helicopter_count=counts["helicopter"],
    )


# -----------------------------------------------------------------------------
# Foreground source manifest and split isolation
# -----------------------------------------------------------------------------
def validate_manifest_filename(filename):
    candidate = Path(filename)
    if not filename or candidate.name != filename or candidate.suffix.lower() != ".png":
        raise ValueError(f"Foreground filename must be a simple .png filename: {filename!r}")


def create_foreground_split_manifest(source_manifest, split_manifest, foreground_dir, seed):
    """Split independent source groups; group membership must be curated by user."""
    source_rows = read_csv(source_manifest)
    if not source_rows:
        raise ValueError(f"No foreground rows in {source_manifest}")
    groups = {}
    seen = set()
    for row in source_rows:
        filename = row.get("filename", "").strip()
        source_group = row.get("source_group", "").strip()
        validate_manifest_filename(filename)
        if not source_group:
            raise ValueError(f"Empty source_group for {filename}")
        if filename in seen:
            raise ValueError(f"Duplicate foreground filename in source manifest: {filename}")
        seen.add(filename)
        path = foreground_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Foreground PNG listed but not found: {path}")
        groups.setdefault(source_group, []).append(filename)

    actual_files = {path.name for path in foreground_dir.glob("*.png")}
    if actual_files != seen:
        missing_from_manifest = sorted(actual_files - seen)
        missing_from_folder = sorted(seen - actual_files)
        raise RuntimeError(
            "Foreground PNG folder and foreground_sources.csv differ. "
            f"Unregistered files: {missing_from_manifest[:10]}; "
            f"missing files: {missing_from_folder[:10]}"
        )

    group_ids = sorted(groups)
    if len(group_ids) < 3:
        raise RuntimeError(
            "At least three independent source_group values are required to create "
            "non-empty train/val/test foreground pools. Do not treat transformed "
            "copies of one source image as independent groups."
        )

    rng = random.Random(seed + 9000)
    rng.shuffle(group_ids)
    n = len(group_ids)
    n_train = max(1, int(n * FOREGROUND_SPLIT_RATIOS["train"]))
    n_val = max(1, int(n * FOREGROUND_SPLIT_RATIOS["val"]))
    if n_train + n_val >= n:
        while n_train + n_val >= n and n_train > 1:
            n_train -= 1
        while n_train + n_val >= n and n_val > 1:
            n_val -= 1
    n_test = n - n_train - n_val
    if n_test < 1:
        raise RuntimeError("Could not allocate at least one independent source group to test")

    allocations = {
        "train": group_ids[:n_train],
        "val": group_ids[n_train:n_train + n_val],
        "test": group_ids[n_train + n_val:],
    }
    group_to_split = {
        group: split
        for split, selected_groups in allocations.items()
        for group in selected_groups
    }

    output_rows = []
    for group in sorted(groups):
        for filename in sorted(groups[group]):
            output_rows.append({
                "filename": filename,
                "source_group": group,
                "split": group_to_split[group],
            })
    write_csv(split_manifest, output_rows, ["filename", "source_group", "split"])
    print("Created foreground_split.csv using source-group isolation:")
    for split in SPLITS:
        files = [row for row in output_rows if row["split"] == split]
        print(f"  {split}: {len(files)} PNGs, {len(allocations[split])} source groups")
    return output_rows


def load_foregrounds_by_split(foreground_dir, source_manifest, split_manifest, seed, rebuild=False):
    if not foreground_dir.is_dir():
        raise FileNotFoundError(f"UAV PNG folder missing: {foreground_dir}")
    if rebuild or not split_manifest.is_file():
        if not source_manifest.is_file():
            raise FileNotFoundError(
                f"Need {source_manifest}. Create it with columns filename,source_group; "
                "source_group must identify the original image/video/source shared by cutouts."
            )
        rows = create_foreground_split_manifest(source_manifest, split_manifest, foreground_dir, seed)
    else:
        rows = read_csv(split_manifest)

    if not rows:
        raise ValueError(f"Foreground split manifest is empty: {split_manifest}")
    required = {"filename", "source_group", "split"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{split_manifest} must contain columns: {sorted(required)}")

    foregrounds = {split: [] for split in SPLITS}
    seen_files = set()
    group_split = {}
    for row in rows:
        filename = row["filename"].strip()
        source_group = row["source_group"].strip()
        split = row["split"].strip()
        validate_manifest_filename(filename)
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r} for foreground {filename}")
        if not source_group:
            raise ValueError(f"Empty source_group for foreground {filename}")
        if filename in seen_files:
            raise ValueError(f"Duplicate foreground in split manifest: {filename}")
        seen_files.add(filename)
        previous = group_split.setdefault(source_group, split)
        if previous != split:
            raise RuntimeError(f"Source group crosses splits: {source_group} -> {previous}, {split}")
        path = foreground_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        image = ensure_alpha(read_image(path, cv2.IMREAD_UNCHANGED))
        if image.shape[2] != 4:
            raise RuntimeError(f"Foreground alpha conversion failed: {filename}")
        foregrounds[split].append((filename, image))

    actual_files = {path.name for path in foreground_dir.glob("*.png")}
    if actual_files != seen_files:
        unregistered = sorted(actual_files - seen_files)
        missing = sorted(seen_files - actual_files)
        raise RuntimeError(
            f"PNG/manifest mismatch. Unregistered={unregistered[:10]}, missing={missing[:10]}"
        )
    for split in SPLITS:
        if not foregrounds[split]:
            raise RuntimeError(f"No UAV foreground PNGs assigned to {split}")

    # If the source manifest is present, ensure the split manifest preserves its grouping.
    if source_manifest.is_file():
        source_rows = read_csv(source_manifest)
        source_map = {row["filename"].strip(): row["source_group"].strip() for row in source_rows}
        split_map = {row["filename"].strip(): row["source_group"].strip() for row in rows}
        if source_map != split_map:
            raise RuntimeError("foreground_split.csv does not match foreground_sources.csv; rebuild the split manifest")

    # Explicit pairwise checks for filename disjointness.
    names = {split: {name for name, _ in foregrounds[split]} for split in SPLITS}
    if names["train"] & names["val"] or names["train"] & names["test"] or names["val"] & names["test"]:
        raise RuntimeError("A foreground PNG is assigned to more than one subset")
    return foregrounds, rows


# -----------------------------------------------------------------------------
# Source frame selection (original behavior retained)
# -----------------------------------------------------------------------------
def choose_inputs(source_dir, video_splits):
    """Choose originals and non-UAV backgrounds from the deduplicated manifest."""
    rows = read_csv(source_dir / "retained_frames.csv")
    if not rows:
        raise ValueError("No deduplicated frames available")
    seen = set()
    for row in rows:
        ident = row["image_id"]
        video_id = row["video_id"]
        if ident in seen or row["split"] not in SPLITS or video_splits.get(video_id) != row["split"]:
            raise ValueError(f"Invalid or duplicate source image: {ident}")
        seen.add(ident)
        for key in ("image_path", "label_path"):
            source = (source_dir / row[key]).resolve()
            if not source.is_relative_to(source_dir.resolve()) or not source.is_file():
                raise ValueError(f"Missing or invalid source path: {ident} {key}")
        if int(row["object_count"]) < 0:
            raise ValueError(f"Invalid object count: {ident}")

    originals, backgrounds = [], []
    for split_index, split in enumerate(SPLITS):
        rng = random.Random(SEED + 100 + split_index)
        group = sorted((row for row in rows if row["split"] == split), key=lambda row: row["image_id"])
        if not group:
            raise ValueError(f"No available source images for {split}")
        if SELECTION_TARGET_COUNTS is None:
            selected = min(len(group), len(group) - int(len(group) * RESERVE_FRACTION))
            n_backgrounds = round(selected * COMPOSITE_FRACTION)
            n_originals = selected - n_backgrounds
        else:
            counts = SELECTION_TARGET_COUNTS[split]
            n_originals = counts["original"]
            n_backgrounds = counts["composite_background"]
        if n_originals < 1 or n_backgrounds < 1 or n_originals + n_backgrounds > len(group):
            raise ValueError(f"Not enough frames for requested {split} selection counts")
        negatives = [row for row in group if int(row["object_count"]) == 0]
        mandatory = {row["image_id"]: row for row in negatives}
        for video_id in sorted({row["video_id"] for row in group}):
            if not any(row["video_id"] == video_id for row in mandatory.values()):
                options = [row for row in group if row["video_id"] == video_id]
                chosen = rng.choice(options)
                mandatory[chosen["image_id"]] = chosen
        if len(mandatory) > n_originals:
            raise ValueError(f"Original quota cannot retain negatives and video coverage in {split}")
        remaining = [row for row in group if row["image_id"] not in mandatory]
        eligible = [row for row in remaining if int(row["object_count"]) > 0 and row["source_category"] in BACKGROUND_CATEGORIES]
        rng.shuffle(eligible)
        if len(eligible) < n_backgrounds:
            raise ValueError(f"Not enough annotated non-UAV backgrounds in {split}")
        chosen_backgrounds = eligible[:n_backgrounds]
        bg_ids = {row["image_id"] for row in chosen_backgrounds}
        available_originals = [row for row in remaining if row["image_id"] not in bg_ids]
        rng.shuffle(available_originals)
        chosen_originals = list(mandatory.values()) + available_originals[:n_originals - len(mandatory)]
        if len(chosen_originals) != n_originals:
            raise ValueError(f"Not enough original frames in {split}")
        originals.extend({**row, "planned_image_id": row["image_id"], "selection_role": "original"} for row in chosen_originals)
        backgrounds.extend({**row, "planned_image_id": "CP_" + row["image_id"], "selection_role": "composite_background"} for row in chosen_backgrounds)
    return originals, backgrounds


# -----------------------------------------------------------------------------
# Main composition routine
# -----------------------------------------------------------------------------
def compose(args):
    global SEED, VARIATIONS_PER_BACKGROUND, MAX_DRONES_PER_IMAGE, EXPECTED_COUNTS
    global SCALE_RANGE, ROTATION_RANGE, PLACEMENT_ATTEMPTS, MAX_IOU_BETWEEN_INSERTED
    global SELECTION_TARGET_COUNTS, RESERVE_FRACTION, COMPOSITE_FRACTION, BACKGROUND_CATEGORIES

    apply_stage_config(globals(), args.config, "paste_uav", [
        "SEED", "VARIATIONS_PER_BACKGROUND", "MAX_DRONES_PER_IMAGE", "EXPECTED_COUNTS",
        "SCALE_RANGE", "ROTATION_RANGE", "PLACEMENT_ATTEMPTS", "MAX_IOU_BETWEEN_INSERTED",
        "SELECTION_TARGET_COUNTS", "RESERVE_FRACTION", "COMPOSITE_FRACTION", "BACKGROUND_CATEGORIES",
    ])
    if VARIATIONS_PER_BACKGROUND < 1 or MAX_DRONES_PER_IMAGE < 1 or PLACEMENT_ATTEMPTS < 1:
        raise ValueError("Invalid paste settings")
    if not BACKGROUND_CATEGORIES or not set(BACKGROUND_CATEGORIES) <= {"airplane", "bird", "helicopter"}:
        raise ValueError("Background categories must exclude UAV")
    if not 0 <= RESERVE_FRACTION < 1 or not 0 <= COMPOSITE_FRACTION < 1:
        raise ValueError("Selection fractions must be in [0,1)")
    if SELECTION_TARGET_COUNTS is not None:
        if (not isinstance(SELECTION_TARGET_COUNTS, dict) or set(SELECTION_TARGET_COUNTS) != set(SPLITS)
                or any(not isinstance(counts, dict) or set(counts) != {"original", "composite_background"}
                       or any(type(n) is not int or n < 1 for n in counts.values())
                       for counts in SELECTION_TARGET_COUNTS.values())):
            raise ValueError("Invalid per-split selection targets")

    foregrounds_by_split, foreground_split_rows = load_foregrounds_by_split(
        args.foreground_dir,
        args.foreground_source_manifest,
        args.foreground_manifest,
        SEED,
        rebuild=args.rebuild_foreground_split,
    )

    source_dir = args.project_dir / "intermediate" / "filtered"
    video_rows = read_csv(args.project_dir / "metadata" / "video_split.csv")
    video_splits = {row["video_id"]: row["split"] for row in video_rows}
    origins, backgrounds = choose_inputs(source_dir, video_splits)

    ids = set()
    for row in origins + backgrounds:
        ident = row["image_id"]
        if ident in ids or row["split"] not in SPLITS or video_splits[row["video_id"]] != row["split"]:
            raise ValueError(f"Invalid sample or split: {ident}")
        ids.add(ident)

    out = args.project_dir / "intermediate" / "composite"
    temp = out.with_name("composite_in_progress")
    if out.exists() or temp.exists():
        raise FileExistsError(f"Output already exists: {out} or {temp}")
    temp.mkdir(parents=True)

    records = []
    used_cutouts = {split: set() for split in SPLITS}
    try:
        for split_index, split in enumerate(SPLITS):
            rng = random.Random(SEED + split_index)
            # Critical isolation: this loop can sample only its own split pool.
            foregrounds = foregrounds_by_split[split]

            for row in [item for item in origins if item["split"] == split]:
                ident = row["planned_image_id"]
                source_image = source_dir / row["image_path"]
                source_label = source_dir / row["label_path"]
                boxes = normalized_labels(source_label)
                image = read_image(source_image)
                rel_image = f"images/{split}/{ident}.png"
                rel_label = f"labels/{split}/{ident}.txt"
                save_png(temp / rel_image, image)
                (temp / rel_label).parent.mkdir(parents=True, exist_ok=True)
                (temp / rel_label).write_text("\n".join(label_lines(boxes)) + "\n", encoding="utf-8")
                records.append(make_record(ident, split, "original", row["video_id"], rel_image, rel_label, boxes, 0))

            for row in [item for item in backgrounds if item["split"] == split]:
                if row["source_category"] == "drone":
                    raise ValueError("UAV background is not a different-category scene")
                original = read_image(source_dir / row["image_path"])
                base_boxes = normalized_labels(source_dir / row["label_path"])
                if not base_boxes or not any(cls != DRONE_CLASS_ID for cls, *_ in base_boxes):
                    raise ValueError("Compositing background must contain another annotated category")
                for variant_index in range(VARIATIONS_PER_BACKGROUND):
                    ident = f"{row['planned_image_id']}_v{variant_index}"
                    background = original.copy()
                    boxes = base_boxes[:]
                    placed = []
                    cutouts = []
                    n = rng.randint(1, min(MAX_DRONES_PER_IMAGE, len(foregrounds)))
                    for name, foreground in rng.sample(foregrounds, n):
                        added = add_one(background, foreground, placed, rng)
                        if added is not None:
                            boxes.append(added)
                            cutouts.append(name)
                            used_cutouts[split].add(name)
                    if not cutouts:
                        raise RuntimeError(f"No UAV could be placed: {ident}")
                    rel_image = f"images/{split}/{ident}.png"
                    rel_label = f"labels/{split}/{ident}.txt"
                    save_png(temp / rel_image, background)
                    (temp / rel_label).parent.mkdir(parents=True, exist_ok=True)
                    (temp / rel_label).write_text("\n".join(label_lines(boxes)) + "\n", encoding="utf-8")
                    records.append(make_record(
                        ident, split, "composite", row["video_id"], rel_image,
                        rel_label, boxes, len(cutouts), ";".join(cutouts),
                    ))

        actual = Counter(row["split"] for row in records)
        if EXPECTED_COUNTS is not None and any(actual[split] != EXPECTED_COUNTS[split] for split in SPLITS):
            raise RuntimeError(f"Image counts do not match generation plan: {actual}")

        write_csv(temp / "dataset_manifest.csv", records, list(records[0]))
        write_csv(temp / "selection_manifest.csv", origins + backgrounds, list((origins + backgrounds)[0]))
        write_csv(temp / "failed_composites.csv", [], ["image_id", "reason"])
        write_csv(temp / "foreground_split.csv", foreground_split_rows, ["filename", "source_group", "split"])
        if args.foreground_source_manifest.is_file():
            shutil.copy2(args.foreground_source_manifest, temp / "foreground_sources.csv")

        foreground_files_by_split = {
            split: [name for name, _ in foregrounds_by_split[split]]
            for split in SPLITS
        }
        foreground_groups_by_split = {
            split: sorted({row["source_group"] for row in foreground_split_rows if row["split"] == split})
            for split in SPLITS
        }
        paste_config = {
            "class_names": CLASS_NAMES,
            "seed": SEED,
            "variants_per_background": VARIATIONS_PER_BACKGROUND,
            "foreground_split_ratios_target": FOREGROUND_SPLIT_RATIOS,
            "foreground_files_by_split": foreground_files_by_split,
            "foreground_source_groups_by_split": foreground_groups_by_split,
            "foreground_files_used_by_split": {split: sorted(used_cutouts[split]) for split in SPLITS},
            "foreground_source_manifest_sha256": sha256_file(args.foreground_source_manifest) if args.foreground_source_manifest.is_file() else None,
            "foreground_split_manifest_sha256": sha256_file(args.foreground_manifest),
            "split_source_groups_are_disjoint": True,
            "split_foreground_files_are_disjoint": True,
            "split_counts": dict(actual),
            "input_manifest_sha256": sha256_file(source_dir / "retained_frames.csv"),
        }
        (temp / "paste_config.json").write_text(json.dumps(paste_config, indent=2, ensure_ascii=False), encoding="utf-8")
        (temp / "GENERATION_COMPLETE.txt").write_text(
            f"Generated RGB samples: {len(records)}\n"
            f"Split counts: {dict(actual)}\n"
            "Foreground PNGs were assigned to split-specific pools.\n",
            encoding="utf-8",
        )
        temp.rename(out)
        print(f"Generated {len(records)} RGB scenes: {dict(actual)} at {out}")
        for split in SPLITS:
            print(f"  {split}: {len(foregrounds_by_split[split])} available PNGs; {len(used_cutouts[split])} distinct PNGs used")
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--foreground-dir", type=Path, default=Path("source_data/uav_cutouts"),
                        help="Folder containing UAV foreground PNG files")
    parser.add_argument("--foreground-source-manifest", type=Path,
                        default=Path("source_data/uav_cutouts/foreground_sources.csv"),
                        help="CSV with columns filename,source_group; source groups must reflect original provenance")
    parser.add_argument("--foreground-manifest", type=Path,
                        default=Path("source_data/uav_cutouts/foreground_split.csv"),
                        help="CSV with columns filename,source_group,split; created if absent")
    parser.add_argument("--rebuild-foreground-split", action="store_true",
                        help="Recreate foreground_split.csv from foreground_sources.csv using the configured seed")
    args = parser.parse_args()
    compose(args)


if __name__ == "__main__":
    main()

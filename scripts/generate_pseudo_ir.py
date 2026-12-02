#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate paired pseudo-infrared images using predicted instance masks.

Ground-truth YOLO labels are retained only as paired downstream detection
annotations. They are never read to predict masks or generate pseudo-IR.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from aimt_config import DEFAULT_PROJECT_DIR, add_common_args, apply_stage_config


# -----------------------------------------------------------------------------
# Paths and dataset settings
# -----------------------------------------------------------------------------
PROJECT_DIR = DEFAULT_PROJECT_DIR
RGB_DIR = PROJECT_DIR / "intermediate" / "composite"
MANIFEST_PATH = RGB_DIR / "dataset_manifest.csv"
VIDEO_SPLIT_PATH = PROJECT_DIR / "metadata" / "video_split.csv"
COMPLETE_PATH = RGB_DIR / "GENERATION_COMPLETE.txt"
FAILED_PATH = RGB_DIR / "failed_composites.csv"
PREVIEW_DIR = PROJECT_DIR / "metadata" / "pseudo_ir_preview"
OUTPUT_DIR = PROJECT_DIR / "intermediate" / "pseudo_ir_seg"

IMAGE_SIZE = 512
SEED = 42
PREVIEW_COUNT = 80
SPLITS = ["train", "val", "test"]
EXPECTED_COUNTS = None

# AIMT class IDs: 0 airplane, 1 bird, 2 drone, 3 helicopter.
CLASS_NAMES = {
    0: "airplane",
    1: "bird",
    2: "drone",
    3: "helicopter",
}

# Model class-name aliases -> AIMT class name.
SEG_CLASS_ALIASES = {
    "airplane": "airplane",
    "aeroplane": "airplane",
    "plane": "airplane",
    "aircraft": "airplane",
    "bird": "bird",
    "drone": "drone",
    "uav": "drone",
    "helicopter": "helicopter",
    "chopper": "helicopter",
}

SAVE_THREE_CHANNELS = True
PRESERVE_PADDING = True

# -----------------------------------------------------------------------------
# Background parameters retained from the supplied AIMT pseudo-IR script
# -----------------------------------------------------------------------------
BACKGROUND_BASE = 8.0
BACKGROUND_WEIGHT = 0.38
BACKGROUND_GAMMA = 1.05
BACKGROUND_SIGMA = 1.2
BACKGROUND_NOISE_STD = 2.0
BACKGROUND_NOISE_GRID = 12
SENSOR_NOISE_STD = 0.5

# -----------------------------------------------------------------------------
# Segmentation-guided foreground-to-pseudo-IR parameters
# -----------------------------------------------------------------------------
SEG_CONF = 0.10
SEG_IOU = 0.70
SEG_IMGSZ = 512
SEG_MAX_DET = 300
MASK_THRESHOLD = 0.50
MIN_MASK_PIXELS = 4

# These class weights follow the user-provided mask-based conversion example.
OBJECT_WEIGHTS = {
    "airplane": 1.2,
    "bird": 1.5,
    "drone": 1.2,
    "helicopter": 1.2,
}
FOREGROUND_GAMMA = 0.85
CENTER_HEAT_GAIN = 40.0
DIFFUSION_SCALE = 0.10
MAX_DIFFUSION_KERNEL = 51
MASK_EDGE_SIGMA_SMALL = 0.45
MASK_EDGE_SIGMA_LARGE = 0.80
FOREGROUND_OPACITY = 0.98
FINAL_GAMMA = 0.90
FINAL_CONTRAST_ALPHA = 1.25
FINAL_CONTRAST_BETA = 10
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)
FINAL_BLUR_KERNEL = (5, 5)
FINAL_BLUR_SIGMA = 1.0

cv2.setNumThreads(1)


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        if not rows:
            raise ValueError(f"No rows to write: {path}")
        fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_seed(text):
    value = hashlib.sha256(f"{SEED}:{text}".encode("utf-8")).hexdigest()
    return int(value[:16], 16)


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Image could not be read: {path}")
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise RuntimeError(f"Expected {IMAGE_SIZE}x{IMAGE_SIZE} BGR image, got {image.shape}: {path}")
    return image


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Image encoding failed: {path}")
    encoded.tofile(str(path))


def validate_parameters():
    if not 0.0 <= BACKGROUND_WEIGHT <= 1.0:
        raise ValueError("BACKGROUND_WEIGHT must be in [0, 1]")
    if BACKGROUND_GAMMA <= 0 or FOREGROUND_GAMMA <= 0 or FINAL_GAMMA <= 0:
        raise ValueError("Gamma values must be positive")
    if not 0.0 <= FOREGROUND_OPACITY <= 1.0:
        raise ValueError("FOREGROUND_OPACITY must be in [0, 1]")
    if not 0.0 < MASK_THRESHOLD < 1.0:
        raise ValueError("MASK_THRESHOLD must be in (0, 1)")
    if not 0.0 < SEG_CONF < 1.0 or not 0.0 < SEG_IOU < 1.0:
        raise ValueError("SEG_CONF and SEG_IOU must be in (0, 1)")
    if set(OBJECT_WEIGHTS) != set(CLASS_NAMES.values()):
        raise ValueError("OBJECT_WEIGHTS must define all four AIMT classes")


# -----------------------------------------------------------------------------
# Dataset and split validation. Labels are checked for pairing only; contents
# are deliberately not loaded in this pseudo-IR generation script.
# -----------------------------------------------------------------------------
def load_dataset():
    if not COMPLETE_PATH.is_file():
        raise RuntimeError(f"RGB dataset completion marker not found: {COMPLETE_PATH}")
    if read_csv(FAILED_PATH):
        raise RuntimeError("failed_composites.csv is not empty; resolve failed RGB samples first")

    rows = read_csv(MANIFEST_PATH)
    video_rows = read_csv(VIDEO_SPLIT_PATH)
    if not rows:
        raise RuntimeError("No RGB samples in dataset_manifest.csv")

    videos = {}
    for row in video_rows:
        video_id = row["video_id"]
        if video_id in videos:
            raise RuntimeError(f"Duplicate video in video_split.csv: {video_id}")
        videos[video_id] = row

    seen_ids = set()
    for row in rows:
        image_id = row["image_id"]
        split = row["split"]
        if image_id in seen_ids:
            raise RuntimeError(f"Duplicate image_id: {image_id}")
        seen_ids.add(image_id)
        if split not in SPLITS:
            raise RuntimeError(f"Unknown split {split!r} for {image_id}")
        if row["background_video_id"] not in videos:
            raise RuntimeError(f"Video not found for sample {image_id}")
        if videos[row["background_video_id"]]["split"] != split:
            raise RuntimeError(f"Video/sample split mismatch: {image_id}")

        image_path = RGB_DIR / row["image_path"]
        label_path = RGB_DIR / row["label_path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        if image_path.stem != label_path.stem or image_path.stem != image_id:
            raise RuntimeError(f"RGB/label filename mismatch: {image_id}")
        if image_path.parent.resolve() != (RGB_DIR / "images" / split).resolve():
            raise RuntimeError(f"RGB path does not match split {split}: {image_id}")
        if label_path.parent.resolve() != (RGB_DIR / "labels" / split).resolve():
            raise RuntimeError(f"Label path does not match split {split}: {image_id}")

    counts = Counter(row["split"] for row in rows)
    if EXPECTED_COUNTS is not None:
        if set(EXPECTED_COUNTS) != set(SPLITS):
            raise ValueError("EXPECTED_COUNTS must define train, val and test")
        mismatch = {split: (counts[split], EXPECTED_COUNTS[split])
                    for split in SPLITS if counts[split] != EXPECTED_COUNTS[split]}
        if mismatch:
            raise RuntimeError(f"Dataset split counts differ from config: {mismatch}")

    print("RGB/label pair paths validated (label contents were not read).")
    for split in SPLITS:
        print(f"  {split}: {counts[split]} images")

    return sorted(rows, key=lambda row: (SPLITS.index(row["split"]), row["image_id"])), videos


def get_content_region(video):
    width = int(video["width"])
    height = int(video["height"])
    if width <= 0 or height <= 0:
        raise ValueError("Invalid source video dimensions")
    ratio = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    new_w = round(width * ratio)
    new_h = round(height * ratio)
    left = (IMAGE_SIZE - new_w) // 2
    top = (IMAGE_SIZE - new_h) // 2
    return left, top, left + new_w, top + new_h


# -----------------------------------------------------------------------------
# Background generation retained from the supplied AIMT script
# -----------------------------------------------------------------------------
def generate_low_frequency_noise(shape, rng):
    height, width = shape
    grid = max(2, int(BACKGROUND_NOISE_GRID))
    noise = rng.normal(0.0, 1.0, (grid, grid)).astype(np.float32)
    noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    noise -= float(noise.mean())
    noise /= max(float(noise.std()), 1e-6)
    return noise * float(BACKGROUND_NOISE_STD)


def generate_background(gray, rng):
    gray_float = gray.astype(np.float32) / 255.0
    background = np.power(gray_float, BACKGROUND_GAMMA) * 255.0
    if BACKGROUND_SIGMA > 0:
        background = cv2.GaussianBlur(
            background, (0, 0), sigmaX=BACKGROUND_SIGMA,
            sigmaY=BACKGROUND_SIGMA, borderType=cv2.BORDER_REFLECT_101
        )
    background = BACKGROUND_BASE + BACKGROUND_WEIGHT * background
    if BACKGROUND_NOISE_STD > 0:
        background += generate_low_frequency_noise(gray.shape, rng)
    if SENSOR_NOISE_STD > 0:
        background += rng.normal(0.0, SENSOR_NOISE_STD, gray.shape).astype(np.float32)
    return np.clip(background, 0.0, 255.0).astype(np.float32)


# -----------------------------------------------------------------------------
# Segmentation model loading and class mapping
# -----------------------------------------------------------------------------
def load_segmentation_model(weights, device=None):
    if weights is None:
        raise ValueError("Segmentation mode requires --seg-weights <path-to-weights.pt>")
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Segmentation weights not found: {weights}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required for segmentation mode. Install the version used by your model, "
            "then rerun this script."
        ) from exc

    model = YOLO(str(weights))
    task = getattr(model, "task", None)
    if task is not None and task != "segment":
        raise RuntimeError(f"The supplied weights are not an instance-segmentation model (task={task!r})")
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    name_to_id = {name: class_id for class_id, name in CLASS_NAMES.items()}
    class_map = {}
    normalized_names = {}
    for model_class_id, model_name in items:
        normalized = str(model_name).strip().lower().replace(" ", "_")
        normalized_names[int(model_class_id)] = str(model_name)
        target_name = SEG_CLASS_ALIASES.get(normalized)
        if target_name is not None:
            class_map[int(model_class_id)] = name_to_id[target_name]

    mapped_names = {CLASS_NAMES[class_id] for class_id in class_map.values()}
    missing = set(CLASS_NAMES.values()) - mapped_names
    if missing:
        raise RuntimeError(
            "The segmentation model does not expose all AIMT classes. "
            f"Missing: {sorted(missing)}. Model names: {normalized_names}. "
            "Use the four-class segmentation weights and check their class names."
        )
    return model, class_map, normalized_names


def predict_instances(image, model, class_map, args, content_region):
    kwargs = {
        "source": image,
        "imgsz": args.seg_imgsz,
        "conf": args.seg_conf,
        "iou": args.seg_iou,
        "max_det": args.seg_max_det,
        "classes": sorted(class_map.keys()),
        "retina_masks": True,
        "verbose": False,
    }
    if args.device:
        kwargs["device"] = args.device

    results = model.predict(**kwargs)
    if not results:
        return []
    result = results[0]
    if result.masks is None or result.boxes is None:
        return []

    masks = result.masks.data
    classes = result.boxes.cls
    confidences = result.boxes.conf
    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)
    if hasattr(classes, "detach"):
        classes = classes.detach().cpu().numpy()
    else:
        classes = np.asarray(classes)
    if hasattr(confidences, "detach"):
        confidences = confidences.detach().cpu().numpy()
    else:
        confidences = np.asarray(confidences)

    if not (len(masks) == len(classes) == len(confidences)):
        raise RuntimeError("Segmentation masks, classes and confidences have different lengths")

    left, top, right, bottom = content_region
    instances = []
    for mask, raw_class, confidence in zip(masks, classes, confidences):
        model_class_id = int(raw_class)
        if model_class_id not in class_map:
            continue
        if mask.shape != (IMAGE_SIZE, IMAGE_SIZE):
            mask = cv2.resize(
                mask.astype(np.float32),
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
        binary = (mask >= MASK_THRESHOLD).astype(np.uint8)
        # Exclude letterbox padding from model-predicted object regions.
        content_mask = np.zeros_like(binary)
        content_mask[top:bottom, left:right] = 1
        binary *= content_mask
        area = int(binary.sum())
        if area < MIN_MASK_PIXELS:
            continue
        ys, xs = np.where(binary > 0)
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
        instances.append({
            "mask": binary,
            "class_id": class_map[model_class_id],
            "category": CLASS_NAMES[class_map[model_class_id]],
            "confidence": float(confidence),
            "bbox": [x1, y1, x2, y2],
            "area": area,
        })
    return instances


# -----------------------------------------------------------------------------
# Mask-guided pseudo-IR rendering
# -----------------------------------------------------------------------------
def _odd_kernel(value, maximum):
    value = max(3, int(value))
    if value % 2 == 0:
        value += 1
    maximum = max(3, int(maximum))
    if maximum % 2 == 0:
        maximum -= 1
    return min(value, maximum)


def mask_to_soft_alpha(binary_mask):
    area = int(binary_mask.sum())
    if area <= 0:
        return np.zeros(binary_mask.shape, dtype=np.float32)
    sigma = MASK_EDGE_SIGMA_SMALL if area < 32 ** 2 else MASK_EDGE_SIGMA_LARGE
    mask_float = binary_mask.astype(np.float32)
    if sigma > 0:
        softened = cv2.GaussianBlur(mask_float, (0, 0), sigmaX=sigma, sigmaY=sigma)
        alpha = np.maximum(mask_float * 0.95, softened)
    else:
        alpha = mask_float
    return np.clip(alpha * FOREGROUND_OPACITY, 0.0, 1.0)


def render_instance_heat(gray_region, instance):
    x1, y1, x2, y2 = instance["bbox"]
    gray_crop = gray_region[y1:y2, x1:x2].astype(np.float32)
    mask = instance["mask"][y1:y2, x1:x2].astype(np.uint8)
    if gray_crop.size == 0 or mask.size == 0 or not np.any(mask):
        return None

    weight = float(OBJECT_WEIGHTS[instance["category"]])
    base_heat = np.power(np.clip(gray_crop / 255.0, 0.0, 1.0), FOREGROUND_GAMMA) * 255.0
    object_heat = base_heat * weight

    # Distance-transform response: the interior receives a stronger response.
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    distance_norm = distance / (float(distance.max()) + 1e-6)
    object_heat += CENTER_HEAT_GAIN * distance_norm * mask

    alpha = mask_to_soft_alpha(mask)
    object_size = int(np.sqrt(max(1, int(mask.sum()))))
    kernel = _odd_kernel(object_size * DIFFUSION_SCALE, MAX_DIFFUSION_KERNEL)
    # A kernel larger than a tiny crop is valid in OpenCV; use a bounded odd kernel.
    diffuse = cv2.GaussianBlur(object_heat, (kernel, kernel), sigmaX=max(0.5, kernel / 2.0))
    layer = np.clip(diffuse, 0.0, 255.0) * alpha
    return x1, y1, x2, y2, layer, alpha


def generate_pseudo_ir(image, image_id, content_region, instances, mode="seg"):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    full_alpha = np.zeros(gray.shape, dtype=np.float32)
    if mode == "gray":
        return gray.copy(), gray, full_alpha, []

    rng = np.random.default_rng(make_seed(image_id))
    if PRESERVE_PADDING:
        left, top, right, bottom = content_region
    else:
        left, top, right, bottom = 0, 0, IMAGE_SIZE, IMAGE_SIZE

    gray_region = gray[top:bottom, left:right]
    background = generate_background(gray_region, rng)
    result = background.copy()
    combined_alpha = np.zeros(gray_region.shape, dtype=np.float32)
    object_records = []

    for index, instance in enumerate(instances):
        # Convert full-image predicted mask/bbox into the active content crop.
        x1, y1, x2, y2 = instance["bbox"]
        cx1, cy1 = max(x1, left), max(y1, top)
        cx2, cy2 = min(x2, right), min(y2, bottom)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        local_instance_mask = instance["mask"][top:bottom, left:right]
        ys, xs = np.where(local_instance_mask > 0)
        if len(xs) == 0:
            continue
        lx1, ly1 = int(xs.min()), int(ys.min())
        lx2, ly2 = int(xs.max()) + 1, int(ys.max()) + 1
        local_instance = dict(instance)
        local_instance["mask"] = local_instance_mask
        local_instance["bbox"] = [lx1, ly1, lx2, ly2]

        rendered = render_instance_heat(gray_region, local_instance)
        if rendered is None:
            continue
        rx1, ry1, rx2, ry2, layer, alpha = rendered
        result[ry1:ry2, rx1:rx2] = np.maximum(
            result[ry1:ry2, rx1:rx2], layer
        )
        combined_alpha[ry1:ry2, rx1:rx2] = np.maximum(
            combined_alpha[ry1:ry2, rx1:rx2], alpha
        )

        box_area = max(1, (rx2 - rx1) * (ry2 - ry1))
        mask_pixels = int(np.count_nonzero(local_instance["mask"]))
        object_records.append({
            "image_id": image_id,
            "object_index": index,
            "class_id": instance["class_id"],
            "category": instance["category"],
            "bbox": [cx1, cy1, cx2, cy2],
            "confidence": round(float(instance["confidence"]), 6),
            "method": "instance_segmentation_mask",
            "status": "ok",
            "foreground_pixels": mask_pixels,
            "foreground_ratio": round(mask_pixels / box_area, 6),
            "mean_foreground_alpha": round(float(alpha[alpha > 0].mean()), 6) if np.any(alpha > 0) else 0.0,
        })

    # Pixels outside predicted masks retain the generated background response.
    result = np.clip(result, 0.0, 255.0)
    result = np.power(result / 255.0, FINAL_GAMMA) * 255.0
    result = cv2.convertScaleAbs(result, alpha=FINAL_CONTRAST_ALPHA, beta=FINAL_CONTRAST_BETA)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
    result = clahe.apply(result.astype(np.uint8))
    if FINAL_BLUR_KERNEL and FINAL_BLUR_SIGMA > 0:
        result = cv2.GaussianBlur(result, FINAL_BLUR_KERNEL, FINAL_BLUR_SIGMA)

    pseudo_ir = gray.copy()
    pseudo_ir[top:bottom, left:right] = result
    full_alpha[top:bottom, left:right] = combined_alpha
    return pseudo_ir, gray, full_alpha, object_records


# -----------------------------------------------------------------------------
# Preview selection and visualization
# -----------------------------------------------------------------------------
def select_preview(rows, videos):
    rng = __import__("random").Random(SEED)
    train_rows = [row for row in rows if row["split"] == "train"]
    groups = defaultdict(list)
    for row in train_rows:
        category = videos[row["background_video_id"]].get("category", "unknown")
        groups[(category, row.get("sample_type", "unknown"))].append(row)
    if not groups:
        return []
    selected = []
    per_group = max(1, PREVIEW_COUNT // len(groups))
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda row: row["image_id"])
        selected.extend(rng.sample(group, min(per_group, len(group))))
    selected_ids = {row["image_id"] for row in selected}
    remaining = [row for row in train_rows if row["image_id"] not in selected_ids]
    needed = min(PREVIEW_COUNT, len(train_rows)) - len(selected)
    if needed > 0:
        selected.extend(rng.sample(remaining, min(needed, len(remaining))))
    return sorted(selected[:PREVIEW_COUNT], key=lambda row: row["image_id"])


def draw_predictions(image, instances):
    output = image.copy()
    colors = {0: (0, 200, 255), 1: (255, 180, 0), 2: (255, 0, 255), 3: (0, 255, 0)}
    for instance in instances:
        x1, y1, x2, y2 = instance["bbox"]
        color = colors[instance["class_id"]]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 1)
        caption = f"{instance['category']} {instance['confidence']:.2f}"
        cv2.putText(output, caption, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return output


def add_title(image, title):
    header = np.full((36, image.shape[1], 3), 35, dtype=np.uint8)
    cv2.putText(header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([header, image])


def make_preview(rgb, gray, pseudo_ir, alpha, instances):
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ir_bgr = cv2.cvtColor(pseudo_ir, cv2.COLOR_GRAY2BGR)
    mask = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    annotated = draw_predictions(ir_bgr, instances)
    top = np.hstack([add_title(rgb, "Original RGB"), add_title(gray_bgr, "Direct Grayscale")])
    bottom = np.hstack([add_title(mask_bgr, "Predicted Segmentation Masks"), add_title(ir_bgr, "Pseudo-Infrared")])
    return np.vstack([top, bottom]), annotated


def calculate_statistics(gray, pseudo_ir, alpha, content_region):
    x1, y1, x2, y2 = content_region
    g = gray[y1:y2, x1:x2].astype(np.float32)
    ir = pseudo_ir[y1:y2, x1:x2].astype(np.float32)
    a = alpha[y1:y2, x1:x2]
    foreground = a > 0.3
    background = a < 0.05
    fg_mean = float(ir[foreground].mean()) if np.any(foreground) else None
    bg_mean = float(ir[background].mean()) if np.any(background) else None
    return {
        "gray_mean": round(float(g.mean()), 6),
        "pseudo_ir_mean": round(float(ir.mean()), 6),
        "pseudo_ir_std": round(float(ir.std()), 6),
        "background_mean": round(bg_mean, 6) if bg_mean is not None else "",
        "foreground_mean": round(fg_mean, 6) if fg_mean is not None else "",
        "foreground_background_difference": round(fg_mean - bg_mean, 6) if fg_mean is not None and bg_mean is not None else "",
        "black_pixel_ratio": round(float(np.mean(ir == 0)), 6),
        "white_pixel_ratio": round(float(np.mean(ir >= 250)), 6),
    }


# -----------------------------------------------------------------------------
# Process one RGB sample. GT labels are not opened/read here.
# -----------------------------------------------------------------------------
def process_image(row, video, output_root, mode, model, class_map, args, save_review=False):
    image_id = row["image_id"]
    split = row["split"]
    rgb_path = RGB_DIR / row["image_path"]
    label_path = RGB_DIR / row["label_path"]  # paired detection label only
    image = read_image(rgb_path)
    content_region = get_content_region(video)

    if mode == "seg":
        instances = predict_instances(image, model, class_map, args, content_region)
    else:
        instances = []

    pseudo_ir, gray, alpha, objects = generate_pseudo_ir(
        image, image_id, content_region, instances, mode=mode
    )

    output_image = cv2.cvtColor(pseudo_ir, cv2.COLOR_GRAY2BGR) if SAVE_THREE_CHANNELS else pseudo_ir
    output_path = output_root / "imagesr" / split / f"{image_id}.png"
    save_image(output_path, output_image)
    saved = cv2.imdecode(np.fromfile(str(output_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if saved is None or not np.array_equal(saved, output_image):
        raise RuntimeError(f"Saved pseudo-IR verification failed: {image_id}")

    if save_review:
        panel, annotated = make_preview(image, gray, pseudo_ir, alpha, instances)
        review_root = output_root / "review" / split / video.get("category", "unknown") / row.get("sample_type", "unknown")
        save_image(review_root / f"{image_id}_compare.png", panel)
        save_image(review_root / f"{image_id}_predictions.png", annotated)

    statistics = calculate_statistics(gray, pseudo_ir, alpha, content_region)
    record = {
        "image_id": image_id,
        "split": split,
        "sample_type": row.get("sample_type", ""),
        "source_video_id": row["background_video_id"],
        "rgb_image_path": row["image_path"],
        "pseudo_ir_image_path": output_path.relative_to(output_root).as_posix(),
        "label_path": row["label_path"],
        "object_count": int(row.get("object_count", 0)),
        "segmentation_instance_count": len(instances),
        "enhanced_objects": len(objects),
        "review_required_objects": 0,
        "generation_mode": mode,
        "segmentation_model_guided": mode == "seg",
        "ground_truth_labels_used_for_generation": False,
        "real_thermal_image": False,
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "stored_channels": 3 if SAVE_THREE_CHANNELS else 1,
        "seed": make_seed(image_id),
        "rgb_sha256": sha256_file(rgb_path),
        "pseudo_ir_sha256": sha256_file(output_path),
        **statistics,
    }
    for obj in objects:
        obj["split"] = split
    return record, objects


# -----------------------------------------------------------------------------
# Statistics, config and pair validation
# -----------------------------------------------------------------------------
def save_statistics(records, output_root):
    summary = []
    metric_names = [
        "gray_mean", "pseudo_ir_mean", "pseudo_ir_std", "background_mean",
        "foreground_mean", "foreground_background_difference",
        "black_pixel_ratio", "white_pixel_ratio",
    ]
    for split in SPLITS + ["all"]:
        group = [r for r in records if split == "all" or r["split"] == split]
        if not group:
            continue
        row = {
            "split": split,
            "image_pairs": len(group),
            "ground_truth_object_count_metadata_only": sum(r["object_count"] for r in group),
            "predicted_instances": sum(r["segmentation_instance_count"] for r in group),
        }
        for key in metric_names:
            values = [float(r[key]) for r in group if r[key] != ""]
            row[key] = round(sum(values) / len(values), 6) if values else ""
        summary.append(row)
    write_csv(output_root / "pseudo_ir_statistics.csv", summary)
    print("\n========== Pseudo-IR generation statistics ==========")
    for row in summary:
        print(f"{row['split']:<6} pairs={row['image_pairs']} predicted_instances={row['predicted_instances']}")


def save_config(output_root, args, model=None, class_map=None, model_names=None):
    weights_path = Path(args.seg_weights) if args.seg_weights else None
    try:
        import ultralytics
        ultralytics_version = getattr(ultralytics, "__version__", "unknown")
    except ImportError:
        ultralytics_version = None
    config = {
        "dataset": "AIMT",
        "mode": args.mode,
        "apply": args.apply,
        "train_only": args.train_only,
        "segmentation_model_guided_generation": args.mode == "seg",
        "ground_truth_labels_used_for_generation": False,
        "ground_truth_labels_role": "paired downstream detection annotations only",
        "real_thermal_data_used": False,
        "physical_thermal_simulation": False,
        "modality_source": "RGB-derived pseudo-infrared representation",
        "image_size": IMAGE_SIZE,
        "save_three_channels": SAVE_THREE_CHANNELS,
        "preserve_padding": PRESERVE_PADDING,
        "seed": SEED,
        "expected_counts": EXPECTED_COUNTS,
        "segmentation_weights": str(weights_path) if weights_path else None,
        "segmentation_weights_sha256": sha256_file(weights_path) if weights_path and weights_path.is_file() else None,
        "segmentation_model_names": model_names or {},
        "segmentation_class_map_model_id_to_aimt_id": class_map or {},
        "segmentation_confidence": SEG_CONF,
        "segmentation_iou": SEG_IOU,
        "segmentation_imgsz": args.seg_imgsz,
        "segmentation_max_det": args.seg_max_det,
        "mask_threshold": MASK_THRESHOLD,
        "min_mask_pixels": MIN_MASK_PIXELS,
        "object_weights": OBJECT_WEIGHTS,
        "foreground_gamma": FOREGROUND_GAMMA,
        "center_heat_gain": CENTER_HEAT_GAIN,
        "diffusion_scale": DIFFUSION_SCALE,
        "max_diffusion_kernel": MAX_DIFFUSION_KERNEL,
        "foreground_opacity": FOREGROUND_OPACITY,
        "background_parameters": {
            "base": BACKGROUND_BASE,
            "weight": BACKGROUND_WEIGHT,
            "gamma": BACKGROUND_GAMMA,
            "sigma": BACKGROUND_SIGMA,
            "noise_std": BACKGROUND_NOISE_STD,
            "noise_grid": BACKGROUND_NOISE_GRID,
            "sensor_noise_std": SENSOR_NOISE_STD,
        },
        "final_mapping": {
            "gamma": FINAL_GAMMA,
            "contrast_alpha": FINAL_CONTRAST_ALPHA,
            "contrast_beta": FINAL_CONTRAST_BETA,
            "clahe_clip_limit": CLAHE_CLIP_LIMIT,
            "clahe_grid_size": CLAHE_GRID_SIZE,
            "blur_kernel": FINAL_BLUR_KERNEL,
            "blur_sigma": FINAL_BLUR_SIGMA,
        },
        "ultralytics_version": ultralytics_version,
        "python_version": sys.version.split()[0],
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "rgb_manifest_sha256": sha256_file(MANIFEST_PATH),
        "video_split_sha256": sha256_file(VIDEO_SPLIT_PATH),
        "source_script_sha256": sha256_file(Path(__file__)),
        "manual_quality_verified": False,
    }
    with (output_root / "pseudo_ir_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4, ensure_ascii=False)


def validate_pairs(records, jobs, output_root):
    expected_ids = {row["image_id"] for row in jobs}
    actual_ids = {row["image_id"] for row in records}
    if len(actual_ids) != len(records) or actual_ids != expected_ids:
        raise RuntimeError("Generated pseudo-IR IDs do not match input RGB IDs")
    registered_paths = set()
    for row in records:
        rgb_path = RGB_DIR / row["rgb_image_path"]
        ir_path = output_root / row["pseudo_ir_image_path"]
        label_path = RGB_DIR / row["label_path"]
        if not rgb_path.is_file() or not ir_path.is_file() or not label_path.is_file():
            raise RuntimeError(f"Incomplete RGB/IR/label pair: {row['image_id']}")
        if rgb_path.stem != ir_path.stem or rgb_path.stem != label_path.stem:
            raise RuntimeError(f"RGB/IR/label stem mismatch: {row['image_id']}")
        registered_paths.add(ir_path.resolve())
    actual_paths = {p.resolve() for p in (output_root / "imagesr").rglob("*.png")}
    if actual_paths != registered_paths:
        raise RuntimeError("Saved pseudo-IR files differ from the generated manifest")
    print("RGB–pseudo-IR–label pairing validated.")


# -----------------------------------------------------------------------------
# Configuration and main
# -----------------------------------------------------------------------------
def configure(args):
    global PROJECT_DIR, RGB_DIR, MANIFEST_PATH, VIDEO_SPLIT_PATH
    global COMPLETE_PATH, FAILED_PATH, PREVIEW_DIR, OUTPUT_DIR
    global SEED, EXPECTED_COUNTS, BACKGROUND_BASE, BACKGROUND_WEIGHT
    global BACKGROUND_GAMMA, BACKGROUND_SIGMA, BACKGROUND_NOISE_STD
    global BACKGROUND_NOISE_GRID, SENSOR_NOISE_STD, OBJECT_WEIGHTS
    global SEG_CONF, SEG_IOU, MASK_THRESHOLD, MIN_MASK_PIXELS
    global FOREGROUND_GAMMA, CENTER_HEAT_GAIN, DIFFUSION_SCALE
    global MAX_DIFFUSION_KERNEL, FOREGROUND_OPACITY

    PROJECT_DIR = args.project_dir
    RGB_DIR = PROJECT_DIR / "intermediate" / "composite"
    MANIFEST_PATH = RGB_DIR / "dataset_manifest.csv"
    VIDEO_SPLIT_PATH = PROJECT_DIR / "metadata" / "video_split.csv"
    COMPLETE_PATH = RGB_DIR / "GENERATION_COMPLETE.txt"
    FAILED_PATH = RGB_DIR / "failed_composites.csv"
    PREVIEW_DIR = PROJECT_DIR / "metadata" / "pseudo_ir_preview"
    OUTPUT_DIR = PROJECT_DIR / "intermediate" / "pseudo_ir_seg"

    # Existing AIMT config keys are retained for compatibility. Legacy
    # box/GrabCut extraction keys are accepted but are not used by this script.
    allowed = [
        "SEED", "EXPECTED_COUNTS", "BACKGROUND_BASE", "BACKGROUND_WEIGHT",
        "BACKGROUND_GAMMA", "BACKGROUND_SIGMA", "BACKGROUND_NOISE_STD",
        "BACKGROUND_NOISE_GRID", "SENSOR_NOISE_STD", "SMALL_OBJECT_AREA",
        "CONTEXT_RATIO", "MIN_COLOR_DISTANCE", "BACKGROUND_TOLERANCE",
        "FOREGROUND_MIN", "FOREGROUND_MAX", "FOREGROUND_GAMMA",
        "SMALL_ALPHA_GAMMA", "SMALL_ALPHA_SIGMA", "LARGE_ALPHA_SIGMA",
        "FOREGROUND_OPACITY", "GRABCUT_ITERATIONS", "MIN_FOREGROUND_PIXELS",
        "FINAL_BLUR_SIGMA", "SEG_CONF", "SEG_IOU", "MASK_THRESHOLD",
        "MIN_MASK_PIXELS", "OBJECT_WEIGHTS", "CENTER_HEAT_GAIN",
        "DIFFUSION_SCALE", "MAX_DIFFUSION_KERNEL",
    ]
    apply_stage_config(globals(), args.config, "generate_pseudo_ir", allowed)
    if EXPECTED_COUNTS is not None:
        if set(EXPECTED_COUNTS) != set(SPLITS) or any(type(v) is not int or v < 0 for v in EXPECTED_COUNTS.values()):
            raise ValueError("EXPECTED_COUNTS must contain non-negative integer train/val/test counts")
    if isinstance(OBJECT_WEIGHTS, dict):
        OBJECT_WEIGHTS = {str(k).lower(): float(v) for k, v in OBJECT_WEIGHTS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["seg", "gray"], default="seg")
    parser.add_argument("--seg-weights", type=Path, default=None,
                        help="Four-class Ultralytics instance-segmentation weights (.pt)")
    parser.add_argument("--seg-conf", type=float, default=None)
    parser.add_argument("--seg-iou", type=float, default=None)
    parser.add_argument("--seg-imgsz", type=int, default=SEG_IMGSZ)
    parser.add_argument("--seg-max-det", type=int, default=SEG_MAX_DET)
    parser.add_argument("--device", type=str, default=None,
                        help="Ultralytics device, e.g. 0, 0,1, cpu")
    parser.add_argument("--apply", action="store_true",
                        help="Process all selected samples; without this flag, generate a preview subset")
    parser.add_argument("--train-only", action="store_true",
                        help="Generate only the training subset")
    add_common_args(parser)
    args = parser.parse_args()
    configure(args)

    # CLI values take precedence; otherwise use values from the stage config.
    global SEG_CONF, SEG_IOU
    args.seg_conf = SEG_CONF if args.seg_conf is None else args.seg_conf
    args.seg_iou = SEG_IOU if args.seg_iou is None else args.seg_iou
    SEG_CONF = args.seg_conf
    SEG_IOU = args.seg_iou
    if args.seg_imgsz <= 0 or args.seg_max_det <= 0:
        parser.error("--seg-imgsz and --seg-max-det must be positive")
    validate_parameters()

    model = None
    class_map = {}
    model_names = {}
    if args.mode == "seg":
        try:
            model, class_map, model_names = load_segmentation_model(args.seg_weights, args.device)
        except Exception as exc:
            parser.error(str(exc))

    rows, videos = load_dataset()
    preview_jobs = select_preview(rows, videos)
    review_ids = {row["image_id"] for row in preview_jobs}

    if not args.apply:
        jobs = preview_jobs
        output_root = PREVIEW_DIR / "seg_v1"
    elif args.train_only:
        jobs = [row for row in rows if row["split"] == "train"]
        output_root = PROJECT_DIR / "intermediate" / "pseudo_ir_seg_train"
    else:
        jobs = rows
        output_root = OUTPUT_DIR if args.mode == "seg" else OUTPUT_DIR.with_name("pseudo_ir_gray")

    if output_root.exists():
        raise RuntimeError(f"Output directory already exists: {output_root}. Move or rename it before rerunning.")
    output_root.mkdir(parents=True, exist_ok=False)
    save_config(output_root, args, model, class_map, model_names)

    print("\n" + "=" * 68)
    print("AIMT segmentation-guided pseudo-infrared generation")
    print(f"Mode: {args.mode} | Samples: {len(jobs)} | Output: {output_root}")
    print("Ground-truth label contents are not used for mask prediction or pseudo-IR generation.")
    print("=" * 68)

    records = []
    all_objects = []
    for index, row in enumerate(jobs, 1):
        video = videos[row["background_video_id"]]
        record, objects = process_image(
            row, video, output_root, args.mode, model, class_map, args,
            save_review=row["image_id"] in review_ids,
        )
        records.append(record)
        all_objects.extend(objects)
        if index % 100 == 0 or index == len(jobs):
            print(f"[{index}/{len(jobs)}] {row['image_id']} predicted_instances={record['segmentation_instance_count']}")

    validate_pairs(records, jobs, output_root)
    write_csv(output_root / "pseudo_ir_manifest.csv", records)
    if all_objects:
        write_csv(output_root / "foreground_statistics.csv", all_objects)
    save_statistics(records, output_root)

    marker = "PREVIEW_COMPLETE.txt" if not args.apply else "GENERATION_COMPLETE.txt"
    (output_root / marker).write_text(
        f"Image pairs: {len(records)}\nMode: {args.mode}\n"
        "Ground-truth labels used for pseudo-IR generation: False\n"
        "Real thermal images: False\nManual quality review: pending\n",
        encoding="utf-8",
    )
    print("\nPseudo-IR generation completed.")
    print(f"Output: {output_root}")


if __name__ == "__main__":
    main()

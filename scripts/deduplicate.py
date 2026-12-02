
import csv
import json
import shutil
import argparse
from pathlib import Path
from aimt_config import DEFAULT_PROJECT_DIR, DEFAULT_RAW_DIR, add_common_args, apply_stage_config
from collections import defaultdict, Counter

import cv2
import numpy as np
import imagehash

from PIL import Image
from skimage.metrics import structural_similarity as ssim


# ==========================================================
# 1. 路径与参数配置
# ==========================================================

PROJECT_DIR = DEFAULT_PROJECT_DIR

INPUT_DIR = PROJECT_DIR / "intermediate" / "original"
OUTPUT_DIR = PROJECT_DIR / "intermediate" / "filtered"

MANIFEST_PATH = INPUT_DIR / "frame_manifest.csv"

# 全局图像相似度
GLOBAL_SSIM_THRESHOLD = 0.95
PHASH_THRESHOLD = 8

# 局部目标相似度
BBOX_IOU_THRESHOLD = 0.70
OBJECT_SSIM_THRESHOLD = 0.90

# 局部目标区域比较尺寸
ROI_SIZE = 32

SPLITS = ["train", "val", "test"]

CLASS_NAMES = {
    0: "airplane",
    1: "bird",
    2: "drone",
    3: "helicopter"
}


# ==========================================================
# 2. 基础工具函数
# ==========================================================

def read_image(path):

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")

    return image


def write_csv(path, rows, fields):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(
        path, "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def load_manifest():

    with open(
        MANIFEST_PATH,
        encoding="utf-8-sig"
    ) as f:

        rows = list(csv.DictReader(f))

    video_splits = defaultdict(set)
    image_ids = set()

    for row in rows:

        video_splits[row["video_id"]].add(
            row["split"]
        )

        if row["image_id"] in image_ids:
            raise RuntimeError(
                f"重复图像编号：{row['image_id']}"
            )

        image_ids.add(row["image_id"])

        if row["split"] not in SPLITS:
            raise RuntimeError(
                f"未知数据子集：{row['split']}"
            )

        for key in ["image_path", "label_path"]:

            if not (INPUT_DIR / row[key]).is_file():
                raise FileNotFoundError(
                    INPUT_DIR / row[key]
                )

    for video_id, splits in video_splits.items():

        if len(splits) > 1:
            raise RuntimeError(
                f"源视频跨集合：{video_id}"
            )

    return rows


# ==========================================================
# 3. 读取YOLO标签
# ==========================================================

def read_labels(path, width, height):

    boxes = []

    with open(path, encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            cls, cx, cy, bw, bh = map(
                float, line.split()
            )

            cls = int(cls)

            if cls not in CLASS_NAMES:
                raise ValueError(
                    f"未知类别：{cls}"
                )

            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height

            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height

            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"无效边界框：{path}"
                )

            boxes.append({
                "class_id": cls,
                "bbox": [x1, y1, x2, y2]
            })

    return boxes


# ==========================================================
# 4. 计算目标框IoU
# ==========================================================

def calculate_iou(box1, box2):

    ax1, ay1, ax2, ay2 = box1
    bx1, by1, bx2, by2 = box2

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area1 = (ax2 - ax1) * (ay2 - ay1)
    area2 = (bx2 - bx1) * (by2 - by1)

    union = area1 + area2 - intersection

    return intersection / max(union, 1e-8)


# ==========================================================
# 5. 提取目标局部图像
# ==========================================================

def crop_roi(gray_image, bbox):

    h, w = gray_image.shape

    x1, y1, x2, y2 = bbox

    x1 = max(0, int(np.floor(x1)))
    y1 = max(0, int(np.floor(y1)))

    x2 = min(w, int(np.ceil(x2)))
    y2 = min(h, int(np.ceil(y2)))

    roi = gray_image[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    return cv2.resize(
        roi,
        (ROI_SIZE, ROI_SIZE),
        interpolation=cv2.INTER_LINEAR
    )


# ==========================================================
# 6. 读取图像及特征
# ==========================================================

def load_sample(row):

    image_path = INPUT_DIR / row["image_path"]
    label_path = INPUT_DIR / row["label_path"]

    image = read_image(image_path)

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    h, w = gray.shape

    boxes = read_labels(
        label_path, w, h
    )

    if len(boxes) != int(row["object_count"]):
        raise RuntimeError(
            f"目标数量与清单不一致：{label_path}"
        )

    phash = imagehash.phash(
        Image.fromarray(gray),
        hash_size=8
    )

    for box in boxes:

        box["roi"] = crop_roi(
            gray, box["bbox"]
        )

    return {
        "row": row,
        "gray": gray,
        "phash": phash,
        "boxes": boxes
    }


# ==========================================================
# 7. 局部目标匹配与相似度判断
# ==========================================================

def compare_objects(sample1, sample2):

    boxes1 = sample1["boxes"]
    boxes2 = sample2["boxes"]

    if len(boxes1) != len(boxes2):
        return False

    classes1 = Counter(
        b["class_id"] for b in boxes1
    )

    classes2 = Counter(
        b["class_id"] for b in boxes2
    )

    if classes1 != classes2:
        return False

    # 两张图像均无目标
    if not boxes1:
        return True

    used_indices = set()

    for box1 in boxes1:

        candidates = []

        for j, box2 in enumerate(boxes2):

            if j in used_indices:
                continue

            if box1["class_id"] != box2["class_id"]:
                continue

            iou = calculate_iou(
                box1["bbox"],
                box2["bbox"]
            )

            if iou >= BBOX_IOU_THRESHOLD:

                candidates.append(
                    (iou, j)
                )

        if not candidates:
            return False

        candidates.sort(reverse=True)

        matched = False

        for iou, j in candidates:

            roi1 = box1["roi"]
            roi2 = boxes2[j]["roi"]

            if roi1 is None or roi2 is None:
                continue

            local_ssim = ssim(
                roi1,
                roi2,
                data_range=255
            )

            if local_ssim >= OBJECT_SSIM_THRESHOLD:

                used_indices.add(j)
                matched = True
                break

        if not matched:
            return False

    return True


# ==========================================================
# 8. 联合去重判定
# ==========================================================

def is_duplicate(reference, current):

    # 不允许跨视频比较
    if (
        reference["row"]["video_id"]
        != current["row"]["video_id"]
    ):
        return False, None, None

    if (
        reference["gray"].shape
        != current["gray"].shape
    ):
        return False, None, None

    # 第一层：pHash快速筛选
    hash_distance = abs(
        reference["phash"]
        - current["phash"]
    )

    if hash_distance >= PHASH_THRESHOLD:
        return False, hash_distance, None

    # 第二层：检查目标位置与局部外观
    if not compare_objects(reference, current):
        return False, hash_distance, None

    # 第三层：全图结构相似性
    global_ssim = ssim(
        reference["gray"],
        current["gray"],
        data_range=255
    )

    if global_ssim < GLOBAL_SSIM_THRESHOLD:

        return False, hash_distance, global_ssim

    return True, hash_distance, global_ssim


# ==========================================================
# 9. 保存保留样本
# ==========================================================

def copy_sample(row, output_root):

    for key in ["image_path", "label_path"]:

        source = INPUT_DIR / row[key]
        destination = output_root / row[key]

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            source, destination
        )


# ==========================================================
# 10. 按视频执行去重
# ==========================================================

def deduplicate(rows, output_root, preview):

    groups = defaultdict(list)

    for row in rows:

        key = (
            row["split"],
            row["video_id"]
        )

        groups[key].append(row)

    retained = []
    removed = []

    for index, (key, video_rows) in enumerate(
        sorted(groups.items()), 1
    ):

        split, video_id = key

        video_rows.sort(
            key=lambda r: int(r["frame_index"])
        )

        reference = None
        keep_count = 0
        remove_count = 0

        for row in video_rows:

            current = load_sample(row)

            if reference is None:

                duplicate = False
                hash_distance = None
                global_ssim = None

            else:

                (
                    duplicate,
                    hash_distance,
                    global_ssim
                ) = is_duplicate(
                    reference, current
                )

            if duplicate:

                removed.append({
                    **row,

                    "reference_image_id":
                        reference["row"]["image_id"],

                    "phash_distance":
                        hash_distance,

                    "global_ssim":
                        round(global_ssim, 6),

                    "reason":
                        "global_and_local_similarity"
                })

                remove_count += 1

            else:

                retained.append(row)

                if not preview:
                    copy_sample(
                        row, output_root
                    )

                # 仅使用上一张保留图像作为参考
                reference = current

                keep_count += 1

        print(
            f"[{index}/{len(groups)}] "
            f"{split:<5} "
            f"{video_id:<24} "
            f"原始={len(video_rows):4d} "
            f"保留={keep_count:4d} "
            f"删除={remove_count:4d}"
        )

    return retained, removed


# ==========================================================
# 11. 数据统计
# ==========================================================

def save_statistics(
    original,
    retained,
    removed,
    output_root
):

    fields = list(original[0].keys())

    write_csv(
        output_root / "retained_frames.csv",
        retained,
        fields
    )

    write_csv(
        output_root / "removed_frames.csv",
        removed,
        fields + [
            "reference_image_id",
            "phash_distance",
            "global_ssim",
            "reason"
        ]
    )

    summary = []

    for split in SPLITS:

        before = [
            r for r in original
            if r["split"] == split
        ]

        after = [
            r for r in retained
            if r["split"] == split
        ]

        if not before:
            continue

        before_count = len(before)
        after_count = len(after)

        summary.append({
            "split": split,

            "original_images": before_count,

            "retained_images": after_count,

            "removed_images":
                before_count - after_count,

            "retention_rate":
                round(
                    after_count / before_count,
                    6
                ),

            "background_images": sum(
                int(r["object_count"]) == 0
                for r in after
            ),

            "total_objects": sum(
                int(r["object_count"])
                for r in after
            ),

            **{
                f"{category}_instances": sum(
                    int(r[f"{category}_count"])
                    for r in after
                )
                for category in CLASS_NAMES.values()
            }
        })

    write_csv(
        output_root / "dedup_statistics.csv",
        summary,
        list(summary[0].keys())
    )

    print("\n" + "=" * 65)
    print("去重结果统计")
    print("=" * 65)

    for row in summary:

        print(
            f"{row['split']:<6} "
            f"原始={row['original_images']} "
            f"保留={row['retained_images']} "
            f"删除={row['removed_images']} "
            f"保留率="
            f"{row['retention_rate']:.2%}"
        )

    print(f"\n原始图像总数：{len(original)}")
    print(f"保留图像总数：{len(retained)}")
    print(f"筛除图像总数：{len(removed)}")


# ==========================================================
# 12. 主程序
# ==========================================================



def configure(args):
    global PROJECT_DIR, INPUT_DIR, OUTPUT_DIR, MANIFEST_PATH
    PROJECT_DIR = args.project_dir
    INPUT_DIR = PROJECT_DIR / 'intermediate' / 'original'
    OUTPUT_DIR = PROJECT_DIR / 'intermediate' / 'filtered'
    MANIFEST_PATH = INPUT_DIR / 'frame_manifest.csv'
    apply_stage_config(globals(), args.config, 'deduplicate', ['GLOBAL_SSIM_THRESHOLD', 'PHASH_THRESHOLD', 'BBOX_IOU_THRESHOLD', 'OBJECT_SSIM_THRESHOLD', 'ROI_SIZE'])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="正式执行全部数据子集去重"
    )

    add_common_args(parser)
    args = parser.parse_args()
    configure(args)

    rows = load_manifest()

    preview = not args.apply

    if preview:

        # 预览模式仅使用训练集确定参数
        rows = [
            row for row in rows
            if row["split"] == "train"
        ]

        output_root = (
            PROJECT_DIR
            / "metadata"
            / "dedup_preview_backup"
        )

        print("当前模式：训练集去重预统计")

    else:

        output_root = OUTPUT_DIR.with_name(
            OUTPUT_DIR.name + "_partial"
        )

        if (
            OUTPUT_DIR.exists()
            or output_root.exists()
        ):
            raise RuntimeError(
                "去重输出目录已经存在，"
                "请先备份旧结果。"
            )

        print("当前模式：正式去重")

    if not rows:
        raise RuntimeError("没有待处理样本")

    output_root.mkdir(
        parents=True, exist_ok=True
    )

    retained, removed = deduplicate(
        rows, output_root, preview
    )

    assert len(retained) + len(removed) == len(rows)

    save_statistics(
        rows,
        retained,
        removed,
        output_root
    )

    config = {
        "mode": "preview" if preview else "apply",
        "comparison_scope": "within_source_video",
        "reference": "last_retained_frame",
        "global_ssim": GLOBAL_SSIM_THRESHOLD,
        "phash_hash_size": 8,
        "phash_distance_less_than": PHASH_THRESHOLD,
        "bbox_iou": BBOX_IOU_THRESHOLD,
        "object_ssim": OBJECT_SSIM_THRESHOLD,
        "roi_size": ROI_SIZE
    }

    with open(
        output_root / "dedup_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    if not preview:

        output_root.rename(OUTPUT_DIR)

        print(
            f"\n正式数据保存至：{OUTPUT_DIR}"
        )

    else:

        print(
            f"\n预统计结果保存至：{output_root}"
        )

        print(
            "预统计没有复制或删除图像。"
        )

    print("\n处理完成！")


if __name__ == "__main__":
    main()

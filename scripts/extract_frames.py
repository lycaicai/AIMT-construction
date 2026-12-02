
import csv
import json
import math
import argparse
from pathlib import Path
from aimt_config import DEFAULT_PROJECT_DIR, DEFAULT_RAW_DIR, add_common_args, apply_stage_config
from collections import Counter, defaultdict

import cv2


# ==========================================================
# 1. 参数配置
# ==========================================================

# 原始视频根目录
RAW_DIR = DEFAULT_RAW_DIR

# AIMT V2 工程目录
PROJECT_DIR = DEFAULT_PROJECT_DIR

# 如果JSON和视频在同一目录，保持None即可
# 如果JSON统一存放在其他目录，则修改为对应路径
# JSON_DIR = None
JSON_DIR = RAW_DIR / "json"

METADATA_DIR = PROJECT_DIR / "metadata"

SPLIT_FILE = METADATA_DIR / "video_split.csv"

OUTPUT_DIR = PROJECT_DIR / "intermediate" / "original"

PREVIEW_DIR = PROJECT_DIR / "preview"

# 目标图像尺寸
IMAGE_SIZE = 512

# 抽帧时间间隔，单位：秒
SAMPLE_INTERVAL = 0.2

# Letterbox填充颜色
PAD_COLOR = (114, 114, 114)

# 类别名称
CLASSES = [
    "airplane",
    "bird",
    "drone",
    "helicopter"
]

SPLITS = ["train", "val", "test"]

# 保持与之前 video_split.csv 中的类别编号一致
CLASS_IDS = {
    "airplane": 0,
    "bird": 1,
    "helicopter": 3,
    "drone": 2
}

COLORS = {
    "airplane": (0, 255, 0),
    "bird": (255, 0, 0),
    "helicopter": (0, 255, 255),
    "drone": (0, 0, 255)
}


# ==========================================================
# 2. 工具函数
# ==========================================================

def write_csv(path, rows, fields):

    with open(
        path, "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_image(path, image):
    """支持Windows中文路径的图像保存。"""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success, encoded = cv2.imencode(
        ".png", image
    )

    if not success:
        raise RuntimeError(
            f"图像编码失败：{path}"
        )

    encoded.tofile(str(path))


def load_video_split():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"找不到视频划分文件：{SPLIT_FILE}"
        )

    with open(
        SPLIT_FILE,
        encoding="utf-8-sig"
    ) as f:

        rows = list(csv.DictReader(f))

    seen_ids = set()

    for row in rows:

        video_id = row["video_id"]

        if video_id in seen_ids:
            raise RuntimeError(
                f"视频编号重复：{video_id}"
            )

        seen_ids.add(video_id)

        category = row["category"]

        if row["split"] not in SPLITS:
            raise ValueError(
                f"未知数据子集：{row['split']}"
            )

        if category not in CLASS_IDS:
            raise ValueError(
                f"未知类别：{category}"
            )

        if int(row["class_id"]) != CLASS_IDS[category]:
            raise ValueError(
                f"类别编号不一致：{video_id}"
            )

    return rows


# ==========================================================
# 3. 建立JSON标注文件索引
# ==========================================================

def build_json_index():

    root = JSON_DIR if JSON_DIR else RAW_DIR

    index = defaultdict(list)

    for path in root.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() == ".json"
        ):

            index[path.name.lower()].append(path)

    return index


def find_json_file(video_path, json_index):

    expected_name = (
        video_path.stem + "_LABELS.json"
    )

    # 优先查找视频所在目录
    if JSON_DIR is None:

        direct_path = (
            video_path.parent / expected_name
        )

        if direct_path.exists():
            return direct_path

    candidates = json_index.get(
        expected_name.lower(), []
    )

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"缺少JSON标注：{expected_name}"
        )

    raise RuntimeError(
        f"发现多个同名JSON：{expected_name}"
    )


# ==========================================================
# 4. 解析JSON标注
# ==========================================================


def parse_frame_annotations(record):
    """
    兼容 MATLAB groundTruth 转换后的多种 JSON 标注格式。

    支持：
    1. []
    2. [x, y, w, h]
    3. [[x, y, w, h], [x, y, w, h]]
    4. {"Position": [x, y, w, h], "LabelUIDs": "..."}
    5. [{"Position": [...]}, {"Position": [...]}]
    6. {"Position": [[...], [...]], "LabelUIDs": [...]}
    """

    def is_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        )

    def extract_positions(values):
        """
        递归提取所有目标矩形框。
        """

        # 空标注
        if values == []:
            return []

        # 字典格式：提取 Position
        if isinstance(values, dict):

            position_key = next(
                (
                    key for key in values
                    if key.lower() == "position"
                ),
                None
            )

            if position_key is None:
                raise ValueError(
                    f"字典标注缺少 Position 字段：{values}"
                )

            return extract_positions(
                values[position_key]
            )

        # 列表格式
        if isinstance(values, list):

            # 单个目标框
            if (
                len(values) == 4
                and all(is_number(v) for v in values)
            ):
                return [values]

            # 多个目标框或嵌套字典
            boxes = []

            for item in values:
                boxes.extend(
                    extract_positions(item)
                )

            return boxes

        # 未知格式不能直接跳过
        raise ValueError(
            f"无法识别的标注格式：{values}"
        )

    # ==================================================
    # 检查每帧标注结构
    # ==================================================

    if not isinstance(record, dict):
        raise ValueError(
            f"每帧标注必须为字典：{record}"
        )

    actual_keys = {
        key.lower()
        for key in record
    }

    if actual_keys != set(CLASS_IDS):
        raise ValueError(
            f"标注类别字段不完整：{actual_keys}"
        )

    result = []

    # ==================================================
    # 逐类别提取目标框
    # ==================================================

    for category, values in record.items():

        category = category.lower()

        if category not in CLASS_IDS:
            raise ValueError(
                f"未知标注类别：{category}"
            )

        boxes = extract_positions(values)

        for box in boxes:

            x, y, w, h = map(float, box)

            # 检查数值有效性
            if not all(
                math.isfinite(v)
                for v in [x, y, w, h]
            ):
                raise ValueError(
                    f"非有限数值标注：{box}"
                )

            # 检查目标框尺寸
            if w <= 0 or h <= 0:
                raise ValueError(
                    f"无效目标尺寸：{box}"
                )

            result.append({
                "category": category,
                "class_id": CLASS_IDS[category],
                "bbox": [x, y, w, h]
            })

    return result


def load_json_annotations(json_path):

    with open(
        json_path,
        "r",
        encoding="utf-8-sig"
    ) as f:

        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(
            f"JSON顶层格式不是列表：{json_path}"
        )

    if not records:
        raise ValueError(
            f"JSON标注为空：{json_path}"
        )

    parsed = []

    for idx, record in enumerate(records):

        try:
            parsed.append(
                parse_frame_annotations(record)
            )

        except Exception as e:

            raise ValueError(
                f"{json_path.name} "
                f"第{idx}帧标注异常：{e}"
            ) from e

    return parsed


# ==========================================================
# 5. Letterbox图像缩放
# ==========================================================

def letterbox(image):

    h, w = image.shape[:2]

    ratio = min(
        IMAGE_SIZE / w,
        IMAGE_SIZE / h
    )

    new_w = round(w * ratio)
    new_h = round(h * ratio)

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    pad_w = IMAGE_SIZE - new_w
    pad_h = IMAGE_SIZE - new_h

    left = pad_w // 2
    right = pad_w - left

    top = pad_h // 2
    bottom = pad_h - top

    output = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=PAD_COLOR
    )

    transform = {
        "scale_x": new_w / w,
        "scale_y": new_h / h,
        "pad_x": left,
        "pad_y": top,
        "original_width": w,
        "original_height": h
    }

    return output, transform


# ==========================================================
# 6. 边界框转换
# ==========================================================

def convert_boxes(
    annotations,
    transform,
    coordinate_origin
):

    result = []

    sx = transform["scale_x"]
    sy = transform["scale_y"]

    px = transform["pad_x"]
    py = transform["pad_y"]

    original_w = transform["original_width"]
    original_h = transform["original_height"]

    for obj in annotations:

        x, y, w, h = obj["bbox"]

        # MATLAB坐标从1开始时，转成0起始坐标
        x -= coordinate_origin
        y -= coordinate_origin

        # 裁剪到原始图像范围内
        x1 = max(0.0, min(x, original_w))
        y1 = max(0.0, min(y, original_h))

        x2 = max(
            0.0,
            min(x + w, original_w)
        )

        y2 = max(
            0.0,
            min(y + h, original_h)
        )

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"目标框完全越界：{obj}"
            )

        # Letterbox坐标转换
        x1_new = x1 * sx + px
        y1_new = y1 * sy + py

        x2_new = x2 * sx + px
        y2_new = y2 * sy + py

        bw = x2_new - x1_new
        bh = y2_new - y1_new

        # YOLO归一化坐标
        cx = (
            (x1_new + x2_new) / 2
            / IMAGE_SIZE
        )

        cy = (
            (y1_new + y2_new) / 2
            / IMAGE_SIZE
        )

        wn = bw / IMAGE_SIZE
        hn = bh / IMAGE_SIZE

        result.append({
            "category": obj["category"],
            "class_id": obj["class_id"],

            "xyxy": [
                x1_new,
                y1_new,
                x2_new,
                y2_new
            ],

            "yolo": [
                cx, cy, wn, hn
            ],

            "width": bw,
            "height": bh
        })

    return result


# ==========================================================
# 7. 保存YOLO标签与可视化
# ==========================================================

def save_yolo_labels(path, boxes):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        for box in boxes:

            cls = box["class_id"]

            values = " ".join(
                f"{v:.8f}"
                for v in box["yolo"]
            )

            f.write(
                f"{cls} {values}\n"
            )


def draw_boxes(image, boxes):

    output = image.copy()

    for box in boxes:

        category = box["category"]

        x1, y1, x2, y2 = [
            round(v)
            for v in box["xyxy"]
        ]

        color = COLORS[category]

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

        cv2.putText(
            output,
            category,
            (x1, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

    return output


# ==========================================================
# 8. 处理单个视频
# ==========================================================

def process_video(
    row,
    json_path,
    output_root,
    coordinate_origin,
    preview=False
):

    video_id = row["video_id"]
    split = row["split"]
    category = row["category"]

    video_path = (
        RAW_DIR / row["video_path"]
    )

    annotations = load_json_annotations(
        json_path
    )

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"无法读取视频：{video_path}"
        )

    manifest = []

    frame_idx = 0
    saved_count = 0

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)

        reported_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(
                f"无效FPS：{video_id}"
            )

        frame_step = max(
            1,
            round(fps * SAMPLE_INTERVAL)
        )

        if reported_frames != len(annotations):

            print(
                f"[警告] {video_id}: "
                f"视频元数据帧数={reported_frames}, "
                f"JSON记录数={len(annotations)}"
            )

        # 预览首帧、中间帧和末帧
        preview_indices = {
            0,
            len(annotations) // 2,
            len(annotations) - 1
        }

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_idx >= len(annotations):

                raise RuntimeError(
                    f"{video_id} 实际帧数"
                    "超过JSON记录数量"
                )

            if preview:

                selected = (
                    frame_idx in preview_indices
                )

            else:

                selected = (
                    frame_idx % frame_step == 0
                )

            if selected:

                image, transform = letterbox(
                    frame
                )

                boxes = convert_boxes(
                    annotations[frame_idx],
                    transform,
                    coordinate_origin
                )

                image_id = (
                    f"{video_id}_"
                    f"f{frame_idx:06d}"
                )

                if preview:

                    preview_image = draw_boxes(
                        image, boxes
                    )

                    save_image(
                        output_root
                        / category
                        / f"{image_id}_preview.png",
                        preview_image
                    )

                else:

                    image_path = (
                        output_root
                        / "images"
                        / split
                        / f"{image_id}.png"
                    )

                    label_path = (
                        output_root
                        / "labels"
                        / split
                        / f"{image_id}.txt"
                    )

                    save_image(
                        image_path,
                        image
                    )

                    save_yolo_labels(
                        label_path,
                        boxes
                    )

                    counts = Counter(
                        b["category"]
                        for b in boxes
                    )

                    manifest.append({
                        "image_id": image_id,
                        "video_id": video_id,
                        "source_category": category,
                        "split": split,

                        "frame_index": frame_idx,

                        "timestamp_seconds": round(
                            frame_idx / fps, 6
                        ),

                        "source_fps": fps,

                        "sampling_stride": frame_step,

                        "actual_sampling_interval": (
                            round(frame_step / fps, 6)
                        ),

                        "sample_type": "original",

                        "object_count": len(boxes),

                        "airplane_count": counts["airplane"],
                        "bird_count": counts["bird"],
                        "drone_count": counts["drone"],
                        "helicopter_count": counts["helicopter"],

                        "image_path": (
                            image_path.relative_to(
                                output_root
                            ).as_posix()
                        ),

                        "label_path": (
                            label_path.relative_to(
                                output_root
                            ).as_posix()
                        )
                    })

                saved_count += 1

            frame_idx += 1

        # 严格检查视频与JSON是否逐帧对应
        if frame_idx != len(annotations):

            raise RuntimeError(
                f"{video_id} 帧数不匹配："
                f"实际解码={frame_idx}, "
                f"JSON={len(annotations)}"
            )

        print(
            f"[完成] {video_id:<24} "
            f"{split:<5} "
            f"视频帧数={frame_idx:<5} "
            f"保存={saved_count}"
        )

    finally:

        cap.release()

    return manifest


# ==========================================================
# 9. 生成统计文件
# ==========================================================

def save_statistics(output_root, manifest):

    fields = [
        "image_id",
        "video_id",
        "source_category",
        "split",
        "frame_index",
        "timestamp_seconds",
        "source_fps",
        "sampling_stride",
        "actual_sampling_interval",
        "sample_type",
        "object_count",
        "airplane_count",
        "bird_count",
        "drone_count",
        "helicopter_count",
        "image_path",
        "label_path"
    ]

    write_csv(
        output_root / "frame_manifest.csv",
        manifest,
        fields
    )

    summary = []

    for split in SPLITS:

        rows = [
            r for r in manifest
            if r["split"] == split
        ]

        summary.append({
            "split": split,

            "source_videos": len({
                r["video_id"]
                for r in rows
            }),

            "images": len(rows),

            "background_images": sum(
                r["object_count"] == 0
                for r in rows
            ),

            "total_objects": sum(
                r["object_count"]
                for r in rows
            ),

            **{
                f"{category}_instances": sum(
                    r[f"{category}_count"]
                    for r in rows
                )
                for category in CLASSES
            }
        })

    write_csv(
        output_root / "extract_statistics.csv",
        summary,
        [
            "split",
            "source_videos",
            "images",
            "background_images",
            "total_objects",
            "airplane_instances",
            "bird_instances",
            "drone_instances",
            "helicopter_instances"
        ]
    )

    print("\n抽帧结果统计：")

    for row in summary:

        print(
            f"{row['split']}: "
            f"{row['images']} 张图像，"
            f"{row['total_objects']} 个目标，"
            f"{row['background_images']} 张无目标图像"
        )

    print(
        f"\n图像总数：{len(manifest)}"
    )


# ==========================================================
# 10. 主程序
# ==========================================================



def configure(args):
    global RAW_DIR, PROJECT_DIR, JSON_DIR, METADATA_DIR, SPLIT_FILE, OUTPUT_DIR, PREVIEW_DIR
    RAW_DIR = args.raw_dir
    PROJECT_DIR = args.project_dir
    JSON_DIR = None if args.json_in_video_dir else (args.json_dir or RAW_DIR / "json")
    METADATA_DIR = PROJECT_DIR / 'metadata'
    SPLIT_FILE = METADATA_DIR / 'video_split.csv'
    OUTPUT_DIR = PROJECT_DIR / 'intermediate' / 'original'
    PREVIEW_DIR = PROJECT_DIR / 'preview'
    apply_stage_config(globals(), args.config, 'extract_frames', ['SAMPLE_INTERVAL'])
    if not math.isfinite(SAMPLE_INTERVAL) or SAMPLE_INTERVAL <= 0:
        raise ValueError('SAMPLE_INTERVAL must be positive and finite')


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--extract",
        action="store_true",
        help="正式批量抽帧"
    )

    parser.add_argument(
        "--origin",
        type=int,
        choices=[0, 1],
        default=1,
        help="JSON边界框坐标起点"
    )

    add_common_args(parser, raw=True)
    args = parser.parse_args()
    configure(args)

    preview = not args.extract

    rows = load_video_split()

    json_index = build_json_index()

    if preview:

        # 每类选择一个训练视频进行预览
        selected_rows = []

        for category in CLASSES:

            candidates = sorted(
                [
                    r for r in rows
                    if r["category"] == category
                    and r["split"] == "train"
                ],
                key=lambda r: r["video_id"]
            )

            if not candidates:
                raise RuntimeError(
                    f"{category}没有训练视频"
                )

            selected_rows.append(
                candidates[0]
            )

        rows = selected_rows

        output_root = PREVIEW_DIR

    else:

        # 使用临时目录，防止处理失败后误用不完整数据
        output_root = OUTPUT_DIR.with_name(
            OUTPUT_DIR.name + "_partial"
        )

        if (
            OUTPUT_DIR.exists()
            or output_root.exists()
        ):
            raise RuntimeError(
                "输出目录已经存在。"
                "请先备份或清理旧结果，"
                "避免混入不同版本的数据。"
            )

    # 先检查所有待处理视频及JSON是否存在
    jobs = []

    for row in rows:

        video_path = (
            RAW_DIR / row["video_path"]
        )

        if not video_path.is_file():
            raise FileNotFoundError(
                video_path
            )

        json_path = find_json_file(
            video_path,
            json_index
        )

        jobs.append(
            (row, json_path)
        )
    # ==================================================
    # 正式抽帧前检查所有JSON标注
    # ==================================================

    print("\n正在检查全部待处理JSON标注...")

    annotation_errors = []

    for idx, (row, json_path) in enumerate(jobs, 1):

        try:
            annotations = load_json_annotations(json_path)

            print(
                f"[检查 {idx}/{len(jobs)}] "
                f"{row['video_id']}："
                f"{len(annotations)} 条标注，正常"
            )

        except Exception as e:

            annotation_errors.append(
                (row["video_id"], str(e))
            )

    if annotation_errors:

        print("\n发现以下标注异常：")

        for video_id, error in annotation_errors:
            print(f"{video_id}: {error}")

        raise RuntimeError(
            f"共有 {len(annotation_errors)} 个视频"
            "存在标注解析问题，停止抽帧。"
        )

    print("\n全部JSON标注格式检查通过！\n")

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)

    print(
        "运行模式："
        + ("标注预览" if preview else "正式抽帧")
    )

    print(
        f"待处理视频：{len(jobs)}"
    )

    print(
        f"坐标起点：{args.origin}"
    )

    print("=" * 60)

    manifest = []

    for idx, (row, json_path) in enumerate(
        jobs, 1
    ):

        print(
            f"[{idx}/{len(jobs)}] "
            f"{row['video_id']}"
        )

        result = process_video(
            row,
            json_path,
            output_root,
            args.origin,
            preview
        )

        manifest.extend(result)

    if not preview:

        save_statistics(
            output_root,
            manifest
        )

        config = {
            "image_size": IMAGE_SIZE,
            "sample_interval_seconds": (
                SAMPLE_INTERVAL
            ),
            "coordinate_origin": args.origin,
            "resize_method": "letterbox",
            "class_ids": CLASS_IDS
        }

        with open(
            output_root / "extract_config.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                config,
                f,
                indent=4
            )

        # 所有视频成功处理后才生成正式目录
        output_root.rename(OUTPUT_DIR)

        print(
            f"\n正式数据保存至：{OUTPUT_DIR}"
        )

    else:

        print(
            f"\n预览结果保存至：{PREVIEW_DIR}"
        )

        print(
            "确认标注框准确后，"
            "再使用 --extract 正式抽帧。"
        )


if __name__ == "__main__":
    main()

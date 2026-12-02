import argparse
import csv
import math
import random
import json
from pathlib import Path
from aimt_config import DEFAULT_PROJECT_DIR, DEFAULT_RAW_DIR, add_common_args, apply_stage_config
from collections import defaultdict


# ==========================================================
# 1. 参数配置
# ==========================================================

METADATA_DIR = DEFAULT_PROJECT_DIR / "metadata"

INVENTORY_PATH = (
    METADATA_DIR / "video_inventory.csv"
)

RANDOM_SEED = 42

# 划分比例
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2

SPLITS = ["train", "val", "test"]

RATIOS = [
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO
]

CLASSES = [
    "airplane",
    "bird",
    "drone",
    "helicopter"
]

# 类别编号（后续应与ICF-Net的YAML配置核对）
CLASS_IDS = {
    "airplane": 0,
    "bird": 1,
    "helicopter": 3,
    "drone": 2
}

# 存在异常视频时是否停止划分
STOP_ON_INVALID = True


# ==========================================================
# 2. 计算每个类别的划分数量
# ==========================================================

def allocate_counts(n):

    """
    按目标比例分配视频数量。

    使用最大余数法，并在视频数量足够时，
    保证每个类别在三个子集中至少有一个视频。
    """

    if n < 3:

        raise ValueError(
            f"某类别只有 {n} 个有效视频，"
            "不足以构建三个独立数据子集。"
        )

    quotas = [
        n * ratio
        for ratio in RATIOS
    ]

    counts = [
        math.floor(q)
        for q in quotas
    ]

    remaining = n - sum(counts)

    # 按小数余数从大到小分配
    order = sorted(
        range(3),
        key=lambda i: (
            -(quotas[i] - counts[i]),
            i
        )
    )

    for i in order[:remaining]:
        counts[i] += 1

    # 保证每个子集至少有一个视频
    for i in range(3):

        if counts[i] == 0:

            donors = [
                j for j in range(3)
                if counts[j] > 1
            ]

            if not donors:
                raise RuntimeError(
                    "无法保证三个子集均非空。"
                )

            donor = max(
                donors,
                key=lambda j: counts[j] - quotas[j]
            )

            counts[donor] -= 1
            counts[i] += 1

    assert sum(counts) == n

    return counts


def write_csv(file_path, rows, fieldnames):

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# 3. 读取原始视频清单
# ==========================================================

def load_inventory():

    if not INVENTORY_PATH.exists():

        raise FileNotFoundError(
            f"找不到视频清单：{INVENTORY_PATH}\n"
            "请先运行 scan_videos.py"
        )

    with open(
        INVENTORY_PATH,
        "r",
        encoding="utf-8-sig"
    ) as f:

        rows = list(csv.DictReader(f))

    invalid_rows = [
        row for row in rows
        if row["status"] != "valid"
    ]

    if invalid_rows and STOP_ON_INVALID:

        raise RuntimeError(
            f"发现 {len(invalid_rows)} 个异常视频。\n"
            "请先检查 invalid_videos.csv，"
            "处理异常后重新扫描。"
        )

    valid_rows = [
        row for row in rows
        if row["status"] == "valid"
    ]

    if not valid_rows:
        raise RuntimeError("没有有效视频可供划分。")

    video_ids = [
        row["video_id"] for row in valid_rows
    ]

    if len(video_ids) != len(set(video_ids)):

        raise RuntimeError(
            "视频编号存在重复，停止划分。"
        )

    return valid_rows


# ==========================================================
# 4. 按类别进行视频级划分
# ==========================================================

def split_videos():

    if not math.isclose(sum(RATIOS), 1.0):

        raise ValueError(
            "训练、验证、测试集比例之和必须为1。"
        )

    if any(r <= 0 for r in RATIOS):

        raise ValueError(
            "三个数据子集的划分比例必须大于0。"
        )

    rng = random.Random(RANDOM_SEED)

    rows = load_inventory()

    grouped = defaultdict(list)

    for row in rows:

        category = row["category"]

        if category not in CLASSES:

            raise ValueError(
                f"未知类别：{category}"
            )

        grouped[category].append(row)

    split_results = {
        "train": [],
        "val": [],
        "test": []
    }

    category_statistics = []

    print("=" * 70)
    print("AIMT V2 视频级分层划分")
    print("=" * 70)

    print(f"随机种子：{RANDOM_SEED}")

    print(
        f"划分比例："
        f"{TRAIN_RATIO:.0%} / "
        f"{VAL_RATIO:.0%} / "
        f"{TEST_RATIO:.0%}"
    )

    for category in CLASSES:

        # 固定初始排序，保证划分可复现
        category_videos = sorted(
            grouped[category],
            key=lambda row: row["video_id"]
        )

        rng.shuffle(category_videos)

        n = len(category_videos)

        n_train, n_val, n_test = (
            allocate_counts(n)
        )

        train_rows = category_videos[:n_train]

        val_rows = category_videos[
            n_train:n_train + n_val
        ]

        test_rows = category_videos[
            n_train + n_val:
        ]

        current_groups = {
            "train": train_rows,
            "val": val_rows,
            "test": test_rows
        }

        for split_name, selected in (
            current_groups.items()
        ):

            for row in selected:

                new_row = dict(row)

                new_row["split"] = split_name

                new_row["class_id"] = (
                    CLASS_IDS[category]
                )

                split_results[
                    split_name
                ].append(new_row)

        category_statistics.append({
            "category": category,

            "train_videos": n_train,
            "val_videos": n_val,
            "test_videos": n_test,

            "total_videos": n,

            "train_frames": sum(
                int(row["frame_count"])
                for row in train_rows
            ),

            "val_frames": sum(
                int(row["frame_count"])
                for row in val_rows
            ),

            "test_frames": sum(
                int(row["frame_count"])
                for row in test_rows
            )
        })

    # ======================================================
    # 5. 检查视频是否跨数据子集
    # ======================================================

    train_ids = {
        row["video_id"]
        for row in split_results["train"]
    }

    val_ids = {
        row["video_id"]
        for row in split_results["val"]
    }

    test_ids = {
        row["video_id"]
        for row in split_results["test"]
    }

    train_val_overlap = train_ids & val_ids
    train_test_overlap = train_ids & test_ids
    val_test_overlap = val_ids & test_ids

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):

        raise RuntimeError(
            "发现跨数据子集的重复视频编号。"
        )

    all_ids = train_ids | val_ids | test_ids

    if len(all_ids) != len(rows):

        raise RuntimeError(
            "划分后的视频总数量与原始清单不一致。"
        )

    # 检查完全相同的视频文件是否跨集合
    hash_sets = {}

    for split_name in SPLITS:

        hash_sets[split_name] = {
            row["sha256"]
            for row in split_results[split_name]
            if row["sha256"]
        }

    if (
        hash_sets["train"] & hash_sets["val"]
        or hash_sets["train"] & hash_sets["test"]
        or hash_sets["val"] & hash_sets["test"]
    ):

        raise RuntimeError(
            "发现完全相同的视频文件跨数据子集。"
        )

    # ======================================================
    # 6. 保存各子集的视频编号
    # ======================================================

    all_split_rows = []

    for split_name in SPLITS:

        selected = sorted(
            split_results[split_name],
            key=lambda row: (
                row["category"],
                row["video_id"]
            )
        )

        output_file = (
            METADATA_DIR
            / f"{split_name}_videos.txt"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            for row in selected:

                f.write(
                    row["video_id"] + "\n"
                )

        all_split_rows.extend(selected)

    # ======================================================
    # 7. 保存完整划分清单
    # ======================================================

    write_csv(
        METADATA_DIR / "video_split.csv",
        all_split_rows,
        [
            "video_id",
            "category",
            "video_path",
            "label_path",
            "width",
            "height",
            "fps",
            "frame_count",
            "duration",
            "sha256",
            "status",
            "reason",
            "split",
            "class_id"
        ]
    )

    # ======================================================
    # 8. 保存划分统计
    # ======================================================

    total_row = {
        "category": "Total"
    }

    for key in [
        "train_videos",
        "val_videos",
        "test_videos",
        "total_videos",
        "train_frames",
        "val_frames",
        "test_frames"
    ]:

        total_row[key] = sum(
            row[key]
            for row in category_statistics
        )

    category_statistics.append(total_row)

    write_csv(
        METADATA_DIR / "split_statistics.csv",
        category_statistics,
        [
            "category",
            "train_videos",
            "val_videos",
            "test_videos",
            "total_videos",
            "train_frames",
            "val_frames",
            "test_frames"
        ]
    )

    # ======================================================
    # 9. 保存可复现的划分配置
    # ======================================================

    config = {
        "random_seed": RANDOM_SEED,

        "split_unit": "source_video",

        "split_method": (
            "class_stratified_random_video_split"
        ),

        "ratios": {
            "train": TRAIN_RATIO,
            "val": VAL_RATIO,
            "test": TEST_RATIO
        },

        "classes": CLASS_IDS,

        "total_videos": len(rows),

        "train_videos": len(train_ids),

        "val_videos": len(val_ids),

        "test_videos": len(test_ids),

        "video_id_overlap": {
            "train_val": sorted(train_val_overlap),
            "train_test": sorted(train_test_overlap),
            "val_test": sorted(val_test_overlap)
        },

        "all_videos_hashed": all(
            bool(row["sha256"])
            for row in rows
        ),

        "recording_session_verified": False,

        "excluded_invalid_videos": (
            not STOP_ON_INVALID
        )
    }

    with open(
        METADATA_DIR / "split_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ======================================================
    # 10. 输出划分结果
    # ======================================================

    print("\n各类别视频划分结果：\n")

    print(
        f"{'Category':<15}"
        f"{'Train':>10}"
        f"{'Val':>10}"
        f"{'Test':>10}"
        f"{'Total':>10}"
    )

    print("-" * 55)

    for row in category_statistics:

        print(
            f"{row['category']:<15}"
            f"{row['train_videos']:>10}"
            f"{row['val_videos']:>10}"
            f"{row['test_videos']:>10}"
            f"{row['total_videos']:>10}"
        )

    total = len(rows)

    print("\n实际视频划分比例：")

    print(
        f"Train：{len(train_ids)} 个 "
        f"({len(train_ids)/total:.2%})"
    )

    print(
        f"Val：{len(val_ids)} 个 "
        f"({len(val_ids)/total:.2%})"
    )

    print(
        f"Test：{len(test_ids)} 个 "
        f"({len(test_ids)/total:.2%})"
    )

    print("\n视频级独立性检查：")

    print(
        f"Train-Val 重叠："
        f"{len(train_val_overlap)}"
    )

    print(
        f"Train-Test 重叠："
        f"{len(train_test_overlap)}"
    )

    print(
        f"Val-Test 重叠："
        f"{len(val_test_overlap)}"
    )

    print("\n视频编号独立性检查通过！")

    print(
        "注意：尚未核实不同视频是否属于"
        "同一采集场次。"
    )

    print(f"\n结果保存至：{METADATA_DIR}")

    print("视频划分完成！")




def configure(args):
    global METADATA_DIR, INVENTORY_PATH
    global RATIOS
    METADATA_DIR = args.project_dir / "metadata"
    INVENTORY_PATH = METADATA_DIR / 'video_inventory.csv'
    apply_stage_config(globals(), args.config, 'split_videos', ['RANDOM_SEED', 'TRAIN_RATIO', 'VAL_RATIO', 'TEST_RATIO'])
    RATIOS = [TRAIN_RATIO, VAL_RATIO, TEST_RATIO]


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    configure(args)
    split_videos()


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Analyze AIMT YOLO labels and plot object size distribution.")
parser.add_argument("--labels", type=Path, required=True, help="Existing label directory")
parser.add_argument("--output", type=Path, default=Path("Figure7.png"))
parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
args = parser.parse_args()
LABEL_DIR = args.labels
IMAGE_SIZE = 512
DRONE_CLASS_ID = 2
if not LABEL_DIR.is_dir():
    parser.error(f"Label directory not found: {LABEL_DIR}")

widths, heights, classes = [], [], []

for path in LABEL_DIR.rglob("*.txt"):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            cls, xc, yc, w, h = map(float, parts)

            if not (0 < w <= 1 and 0 < h <= 1):
                continue

            classes.append(int(cls))
            widths.append(w * IMAGE_SIZE)
            heights.append(h * IMAGE_SIZE)

widths = np.asarray(widths)
heights = np.asarray(heights)
classes = np.asarray(classes)

if len(widths) == 0:
    raise RuntimeError("No valid YOLO annotations found.")

areas = widths * heights

small = areas < 32**2
medium = (areas >= 32**2) & (areas < 96**2)
large = areas >= 96**2

print("===== All classes =====")
print(f"Total:  {len(widths)}")
print(f"Small:  {small.sum()}")
print(f"Medium: {medium.sum()}")
print(f"Large:  {large.sum()}")

drone = classes == DRONE_CLASS_ID

print("\n===== Drone only =====")
print(f"Total:  {drone.sum()}")
print(f"Small:  {(drone & small).sum()}")
print(f"Medium: {(drone & medium).sum()}")
print(f"Large:  {(drone & large).sum()}")

print("\n===== Actual size ranges =====")
print(f"Maximum width:  {widths.max():.2f} px")
print(f"Maximum height: {heights.max():.2f} px")
print(f"Maximum area:   {areas.max():.2f} px^2")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (a) Full distribution, without clipping or quantization
axes[0].scatter(
    widths, heights, s=10, color="gray", alpha=0.35
)
axes[0].set_xlim(0, max(65, widths.max() * 1.05))
axes[0].set_ylim(0, max(65, heights.max() * 1.05))
axes[0].set_title("(a) Full distribution")

# (b) Zoomed view of densely distributed small targets
axes[1].scatter(
    widths, heights, s=10, color="gray", alpha=0.35
)
axes[1].set_xlim(0, 60)
axes[1].set_ylim(0, 60)
axes[1].set_title("(b) Enlarged view (0-60 pixels)")

for ax in axes:
    ax.set_xlabel("Target width (pixels)", fontsize=12)
    ax.set_ylabel("Target height (pixels)", fontsize=12)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.15)

plt.tight_layout()
args.output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(args.output, dpi=600, bbox_inches="tight")
if not args.no_show:
    plt.show()
plt.close(fig)

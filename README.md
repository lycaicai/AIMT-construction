# AIMT dataset construction

This repository provides the scripts and configuration used to construct paired RGB and pseudo-infrared images for four aerial-object classes: **0 airplane, 1 bird, 2 UAV, 3 helicopter**. The RGB images come from annotated visible-light videos. Multi-target scenes are created by pasting transparent UAV PNGs onto frames containing other annotated object classes. Pseudo-infrared images are generated from the corresponding RGB images; they are not camera-captured infrared images.

## Files and workflow

| Script | Purpose |
|---|---|
| `mat2json.m` | Convert MATLAB `groundTruth` annotations to JSON. |
| `scan_videos.py` | Inventory the source videos and annotations. |
| `split_videos.py` | Partition videos by class into train, validation and test sets. |
| `extract_frames.py` | Sample frames and convert annotations to YOLO labels. |
| `deduplicate.py` | Remove redundant frames. |
| `paste_uav.py` | Select original images and eligible non-UAV backgrounds, paste UAV foregrounds, and save RGB images and labels. |
| `generate_pseudo_ir.py` | Generate paired pseudo-infrared images. |

`aimt_config.py` provides common paths and configuration loading. The pipeline parameters are in `configs/aimt_9000_plan.json`; Python dependencies are in `requirements.txt`.

## Input data

- Place the public `.mp4` videos and corresponding `_LABELS.mat` files in `source_data/Video_V/`. Source: Svanström, Alonso-Fernandez and Englund, [Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), *Data in Brief* 39 (2021), 107521, DOI: 10.1016/j.dib.2021.107521.
- Place transparent UAV foreground PNGs in `source_data/uav_cutouts/`. These PNGs are separate source images used for compositing.
- Use MATLAB with Computer Vision Toolbox to convert the `.mat` annotations, or place already converted JSON files in `source_data/Video_V/json/`.

The input directories are empty placeholders in the repository. Download the videos and provide the UAV PNGs locally before running the pipeline; `.gitignore` excludes the input files from Git.

## Run

From the repository root, convert annotations in MATLAB if needed:

```matlab
addpath('scripts');
mat2json('source_data/Video_V');
```

Then run:

```bash
python -m pip install -r requirements.txt
python scripts/scan_videos.py --raw-dir source_data/Video_V
python scripts/split_videos.py --config configs/aimt_9000_plan.json
python scripts/extract_frames.py --raw-dir source_data/Video_V --origin 1 --extract --config configs/aimt_9000_plan.json
python scripts/deduplicate.py --apply --config configs/aimt_9000_plan.json
python scripts/paste_uav.py --foreground-dir source_data/uav_cutouts --config configs/aimt_9000_plan.json
python scripts/generate_pseudo_ir.py --apply --mode guided --allow-annotation-guided-eval --config configs/aimt_9000_plan.json
```

Check the annotation coordinate origin before using `--origin 1`. Outputs are written to `working_data/`. Run the pipeline in a fresh working directory.

## Construction settings

The configuration partitions source videos by class in a **7:1:2** ratio and samples frames at **0.2 s** intervals. It selects 3,780/540/1,080 original images and 840/120/240 annotated non-UAV backgrounds for train/validation/test. Three composited variants per background yield **6,300/900/1,800 pairs**, or **9,000 generated RGB–pseudo-IR pairs**. Following manual quality screening, the reported dataset contains **5,519/788/1,577 pairs**, or **7,884 pairs** in total. The scripts implement generation; manual screening is performed separately.

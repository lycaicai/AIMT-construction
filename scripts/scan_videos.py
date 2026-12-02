"""Create a video inventory for the four-category visible-light source dataset.
New utility, not a recovered copy of the historical scanner.
"""
import argparse
import csv
import hashlib
import math
import re
from pathlib import Path
import cv2
from aimt_config import add_common_args

FIELDS = ['video_id','category','video_path','label_path','width','height','fps','frame_count','duration','sha256','status','reason']
NAME = re.compile(r'V_(AIRPLANE|BIRD|DRONE|HELICOPTER)_\d+', re.I)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def scan(raw_dir):
    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    videos = sorted(p for p in raw_dir.rglob('*') if p.is_file() and p.suffix.lower() == '.mp4' and NAME.fullmatch(p.stem))
    if not videos:
        raise ValueError('No V_AIRPLANE/BIRD/DRONE/HELICOPTER_*.mp4 files found')
    ids = set()
    rows = []
    for p in videos:
        video_id = p.stem
        if video_id.casefold() in ids:
            raise ValueError(f'Duplicate video ID: {video_id}')
        ids.add(video_id.casefold())
        label = p.with_name(p.stem + '_LABELS.mat')
        reason = []
        if not label.is_file():
            reason.append('missing_mat_annotation')
        cap = cv2.VideoCapture(str(p))
        try:
            opened = cap.isOpened()
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            readable, _ = cap.read() if opened else (False, None)
        finally:
            cap.release()
        valid_meta = all(math.isfinite(n) and n > 0 for n in (width,height,fps,count))
        if not opened or not readable or not valid_meta:
            reason.append('unreadable_video_or_metadata')
        rows.append(dict(video_id=video_id, category=NAME.fullmatch(video_id).group(1).lower(),
                         video_path=p.relative_to(raw_dir).as_posix(), label_path=label.relative_to(raw_dir).as_posix(),
                         width=int(width) if valid_meta else 0, height=int(height) if valid_meta else 0,
                         fps=fps if valid_meta else 0, frame_count=int(count) if valid_meta else 0,
                         duration=count/fps if valid_meta else 0, sha256=digest(p),
                         status='invalid' if reason else 'valid', reason=';'.join(reason)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, raw=True)
    args = parser.parse_args()
    rows = scan(args.raw_dir)
    root = args.project_dir/'metadata'
    root.mkdir(parents=True, exist_ok=True)
    for name, data in [('video_inventory.csv',rows),('invalid_videos.csv',[r for r in rows if r['status']!='valid'])]:
        if (root/name).exists():
            raise FileExistsError(root/name)
    for name, data in [('video_inventory.csv',rows),('invalid_videos.csv',[r for r in rows if r['status']!='valid'])]:
        with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(data)
    bad=sum(r['status']!='valid' for r in rows)
    print(f'Videos: {len(rows)}; invalid: {bad}')
    if bad:
        raise SystemExit('Check invalid_videos.csv before splitting')

if __name__=='__main__':
    main()

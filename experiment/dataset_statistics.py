#!/usr/bin/env python3
"""Read-only statistics for existing AIMT YOLO detection splits.
"""
import argparse
import csv
import math
from pathlib import Path
from collections import Counter

NAMES = ('AIRPLANE', 'BIRD', 'DRONE', 'HELICOPTER')
SPLITS = ('train', 'val', 'test')
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def image_label(image, root):
    try:
        rel = image.relative_to(root / 'images')
    except ValueError:
        raise ValueError(f'Image must be under {root / "images"}: {image}')
    return (root / 'labels' / rel).with_suffix('.txt')


def load_images(root, split, listing):
    if listing:
        listing = listing.resolve()
        paths = []
        for line in listing.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            p = Path(line.strip())
            # Relative paths are interpreted relative to the list file.
            paths.append((p if p.is_absolute() else listing.parent / p).resolve())
    else:
        directory = root / 'images' / split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        paths = sorted(p.resolve() for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
    if len(paths) != len(set(paths)):
        raise ValueError(f'Duplicate image paths in {split}')
    return paths


def summarize(root, split, images, size):
    counts, presence, scales = Counter(), Counter(), Counter()
    per_class_scale = Counter()
    issues = []
    row = dict(split=split, images=len(images), missing_images=0, missing_labels=0,
               invalid_rows=0, empty_images=0, single_target_images=0, multi_target_images=0)
    for image in images:
        if not image.is_file():
            row['missing_images'] += 1
            issues.append((split, str(image), 0, 'Missing image'))
            continue
        label = image_label(image, root)
        if not label.is_file():
            row['missing_labels'] += 1
            issues.append((split, str(label), 0, 'Missing label'))
            continue
        local = Counter()
        for lineno, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
            if not line.strip():
                continue
            try:
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError('Expected five YOLO detection fields')
                c, x, y, w, h = map(float, parts)
                if not all(map(math.isfinite, (c,x,y,w,h))):
                    raise ValueError('Non-finite value')
                if not c.is_integer() or not 0 <= c < len(NAMES):
                    raise ValueError('Invalid class ID')
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError('Invalid normalized coordinates')
                if min(x-w/2,y-h/2) < -1e-6 or max(x+w/2,y+h/2) > 1+1e-6:
                    raise ValueError('Bounding box outside image')
            except ValueError as exc:
                row['invalid_rows'] += 1
                issues.append((split, str(label), lineno, str(exc)))
                continue
            cid = int(c)
            area = w*h*size*size
            scale = 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'
            local[cid] += 1
            scales[scale] += 1
            per_class_scale[cid, scale] += 1
        counts.update(local)
        presence.update(local.keys())
        n = sum(local.values())
        row['empty_images' if n == 0 else 'single_target_images' if n == 1 else 'multi_target_images'] += 1
    row['instances'] = sum(counts.values())
    for cid, name in enumerate(NAMES):
        row[name+'_instances'] = counts[cid]
        row[name+'_images'] = presence[cid]
        for scale in ('small','medium','large'):
            row[name+'_'+scale] = per_class_scale[cid,scale]
    for scale in ('small','medium','large'):
        row[scale] = scales[scale]
    return row, issues


def table(rows, fields):
    print('| ' + ' | '.join(fields) + ' |')
    print('| ' + ' | '.join(['---']*len(fields)) + ' |')
    for row in rows:
        print('| ' + ' | '.join(str(row[k]) for k in fields) + ' |')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Dataset root containing images/ and labels/')
    for split in SPLITS:
        parser.add_argument('--'+split+'-list', type=Path, help='Existing image list; relative paths resolved against its directory')
    parser.add_argument('--image-size', type=int, default=512, help='Square image size used for area statistics')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.image_size <= 0:
        parser.error('--image-size must be positive')
    root = args.root.resolve()
    rows, issues, seen = [], [], set()
    for split in SPLITS:
        images = load_images(root, split, getattr(args, split+'_list'))
        overlap = seen.intersection(images)
        if overlap:
            raise ValueError(f'{split}: {len(overlap)} image paths also appear in earlier splits')
        seen.update(images)
        row, errors = summarize(root, split, images, args.image_size)
        rows.append(row)
        issues.extend(errors)
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'split'}
    total['split'] = 'all'
    rows.append(total)
    for title, fields in [('Instance counts', ['split','images']+[n+'_instances' for n in NAMES]+['instances']),
                          ('Images containing each class', ['split','images']+[n+'_images' for n in NAMES]),
                          ('Object sizes and multiplicity', ['split','small','medium','large','empty_images','single_target_images','multi_target_images']),
                          ('Data quality', ['split','missing_images','missing_labels','invalid_rows'])]:
        print('\n'+title)
        table(rows, fields)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    issue_path = args.output.with_name(args.output.stem+'_issues.csv')
    with issue_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['split','path','line','issue']); writer.writerows(issues)
    print(f'\nSaved {args.output} and {issue_path}')
    if issues:
        print('WARNING: Invalid rows are excluded; missing files are not counted as empty images. Review issues before using totals.')
    print('Note: path overlap checks do not establish source-video independence.')
    return 1 if issues else 0

if __name__ == '__main__':
    raise SystemExit(main())

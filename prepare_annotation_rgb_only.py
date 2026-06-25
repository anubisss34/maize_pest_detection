"""
Prepare Annotation Batch 2 (Native RGB Only)
- Selects the 38 valid RGB JPG images from archive/0002/0002.
- Splitting into 3 folders as requested.
"""

import os
import shutil
import re

SOURCE_DIR = r"C:\seg_pest\archive\0002\0002"
OUTPUT_BASE = r"C:\seg_pest\annotation_batch_2"
MIN_SIZE = 500 * 1024  # 500 KB to skip thumbnails/corrupted

def collect_jpgs(folder):
    result = []
    rgb_re = re.compile(r'.*_RGB\.JPG$', re.IGNORECASE)
    for fname in sorted(os.listdir(folder)):
        if rgb_re.match(fname):
            fpath = os.path.join(folder, fname)
            size = os.path.getsize(fpath)
            if size >= MIN_SIZE:
                result.append(fpath)
    return result

valid_jpgs = collect_jpgs(SOURCE_DIR)
print(f"Found {len(valid_jpgs)} valid native RGB JPGs in {SOURCE_DIR}")

# Clear and recreate output directory
if os.path.exists(OUTPUT_BASE):
    shutil.rmtree(OUTPUT_BASE)
os.makedirs(OUTPUT_BASE)

# Split into 3 folders
NUM_FOLDERS = 3
base_count = len(valid_jpgs) // NUM_FOLDERS
remainder = len(valid_jpgs) % NUM_FOLDERS

idx = 0
for b in range(1, NUM_FOLDERS + 1):
    count = base_count + (1 if b <= remainder else 0)
    batch_dir = os.path.join(OUTPUT_BASE, f"batch_{b}")
    os.makedirs(batch_dir)
    
    for _ in range(count):
        src = valid_jpgs[idx]
        fname = os.path.basename(src)
        shutil.copy2(src, os.path.join(batch_dir, fname))
        idx += 1
        
    files = os.listdir(batch_dir)
    print(f"  batch_{b}: {len(files)} images")

print(f"\nDone! {len(valid_jpgs)} images split into {NUM_FOLDERS} folders in {OUTPUT_BASE}")

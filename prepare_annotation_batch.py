"""
Prepare Annotation Batch 2
- Combines existing RGB JPGs from 0002/0002 with TIF-band-to-RGB conversions
- Strategy: R=RED, G=GRE, B=NIR (natural-looking false colour for vegetation)
- Previously annotated: frames 0000-0049 from 0001 flight (062403)
- Selects 100 images (evenly spread) from unannotated frames in 0001 and 0002
- Splits into 5 folders of 20 under annotation_batch_2/
- Backs up model checkpoint to archive/checkpoint_backup_before_batch2/
"""

import os, shutil, re, sys
import numpy as np
import tifffile
from PIL import Image

# ---- Paths ----
FOLDER_0001   = r"C:\seg_pest\archive\0001\0001"
FOLDER_0002   = r"C:\seg_pest\archive\0002\0002"
OUTPUT_BASE   = r"C:\seg_pest\annotation_batch_2"
CKPT_SRC      = r"C:\seg_pest\Maize_Pest_AI\checkpoints"
CKPT_BACKUP   = r"C:\seg_pest\archive\checkpoint_backup_before_batch2"

# Frames already annotated (roboflow_upload had 0000-0049 from 0001 / flight 062403)
ANNOTATED_FRAMES = set(range(50))
TARGET = 100
BATCH_SIZE = 20

# ---- Helpers ----
def tif_to_rgb_array(red_path, gre_path, nir_path):
    """Read RED, GRE, NIR TIFs and return an 8-bit RGB numpy array."""
    def read_band(p):
        img = tifffile.imread(p).astype(np.float32)
        # Normalise: clip at 1st-99th percentile then scale to 0-255
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
        return (img * 255).astype(np.uint8)
    r = read_band(red_path)
    g = read_band(gre_path)
    b = read_band(nir_path)
    return np.stack([r, g, b], axis=2)

def convert_frame(folder, frame_num, out_path):
    """Convert a spectral TIF frame to RGB JPG. Return True on success."""
    frame_str = f"{frame_num:04d}"
    # Find matching files
    red = nir = gre = None
    for f in os.listdir(folder):
        m = re.search(r'_(\d{4})_(GRE|NIR|RED)\.TIF$', f, re.IGNORECASE)
        if m and int(m.group(1)) == frame_num:
            band = m.group(2).upper()
            if band == 'RED': red = os.path.join(folder, f)
            elif band == 'GRE': gre = os.path.join(folder, f)
            elif band == 'NIR': nir = os.path.join(folder, f)
    if not (red and gre and nir):
        return False
    try:
        rgb = tif_to_rgb_array(red, gre, nir)
        Image.fromarray(rgb).save(out_path, 'JPEG', quality=92)
        return True
    except Exception as e:
        print(f"  ERROR converting frame {frame_str}: {e}")
        return False

def get_all_frames(folder):
    """Get sorted unique frame numbers from GRE TIF files."""
    frames = set()
    for f in os.listdir(folder):
        m = re.search(r'_(\d{4})_GRE\.TIF$', f, re.IGNORECASE)
        if m:
            frames.add(int(m.group(1)))
    return sorted(frames)

def copy_existing_rgb(folder, frame_num, out_path):
    """If an RGB JPG exists for this frame, copy it. Return True on success."""
    for f in os.listdir(folder):
        m = re.search(r'_(\d{4})_RGB\.JPG$', f, re.IGNORECASE)
        if m and int(m.group(1)) == frame_num:
            shutil.copy2(os.path.join(folder, f), out_path)
            return True
    return False

# ---- Build candidate list (frame, folder, flight_tag) ----
print("Scanning frames...")
candidates = []

# 0001: skip frames 0-49 (annotated), take 50-234
frames_0001 = [f for f in get_all_frames(FOLDER_0001) if f not in ANNOTATED_FRAMES]
for fr in frames_0001:
    candidates.append(('0001', FOLDER_0001, fr))

# 0002: all frames are fresh (different flight)
frames_0002 = get_all_frames(FOLDER_0002)
for fr in frames_0002:
    candidates.append(('0002', FOLDER_0002, fr))

print(f"  0001 candidates (frames 50+): {len(frames_0001)}")
print(f"  0002 candidates (all frames): {len(frames_0002)}")
print(f"  Total: {len(candidates)}")

# Select 100 evenly spaced
if len(candidates) <= TARGET:
    selected = candidates
else:
    step = len(candidates) / TARGET
    selected = [candidates[int(i * step)] for i in range(TARGET)]

print(f"Selected {len(selected)} frames\n")

# ---- Clear output directory ----
if os.path.exists(OUTPUT_BASE):
    shutil.rmtree(OUTPUT_BASE)
os.makedirs(OUTPUT_BASE)

# Temp dir for converted images
tmp_dir = os.path.join(OUTPUT_BASE, "_tmp")
os.makedirs(tmp_dir)

# ---- Convert / copy images ----
print("Processing images...")
ready = []
for flight, folder, frame in selected:
    fname = f"flight{flight}_frame{frame:04d}_RGB.jpg"
    out_path = os.path.join(tmp_dir, fname)
    # Try existing RGB first, else convert
    if copy_existing_rgb(folder, frame, out_path):
        ready.append((fname, out_path))
        print(f"  [copy ] flight{flight} frame {frame:04d}")
    elif convert_frame(folder, frame, out_path):
        ready.append((fname, out_path))
        print(f"  [conv ] flight{flight} frame {frame:04d}")
    else:
        print(f"  [SKIP ] flight{flight} frame {frame:04d} - could not process")

print(f"\n{len(ready)} images ready")

# ---- Distribute into 5 batch folders ----
n = len(ready)
base = n // 5
rem  = n % 5
print("\nCreating batch folders:")
idx = 0
for b in range(1, 6):
    count = base + (1 if b <= rem else 0)
    batch_dir = os.path.join(OUTPUT_BASE, f"batch_{b}")
    os.makedirs(batch_dir)
    for _ in range(count):
        fname, src = ready[idx]
        shutil.copy2(src, os.path.join(batch_dir, fname))
        idx += 1
    print(f"  batch_{b}: {count} images")

# Remove temp dir
shutil.rmtree(tmp_dir)
print(f"\nDone! {n} images in 5 folders -> {OUTPUT_BASE}")

# ---- Checkpoint backup ----
print(f"\nBacking up model checkpoints...")
if os.path.exists(CKPT_BACKUP):
    print("  Backup already exists, skipping.")
else:
    shutil.copytree(CKPT_SRC, CKPT_BACKUP)
    backed = os.listdir(CKPT_BACKUP)
    print(f"  Backed up {len(backed)} files:")
    for f in backed:
        mb = os.path.getsize(os.path.join(CKPT_BACKUP, f)) // (1024*1024)
        print(f"    {f}  ({mb} MB)")

print("\nAll done! Ready for Roboflow upload.")

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MASK_DIR = Path("C:/Users/Lenova/Documents/seg_pest/unsupervised_results")
RGB_DIR = Path("C:/Users/Lenova/Documents/seg_pest/data/height_10m/RGB")
OUT_DIR = Path("C:/Users/Lenova/Documents/seg_pest/unsupervised_results/rgb_overlays")
OUT_DIR.mkdir(exist_ok=True)

indices_to_process = ["0011", "0014", "0016"]

for idx in indices_to_process:
    mask_path = MASK_DIR / f"{idx}_pest_mask.png"
    rgb_matches = list(RGB_DIR.glob(f"*{idx}*"))
    
    if not mask_path.exists() or not rgb_matches:
        print(f"[{idx}] Missing mask or RGB image")
        continue
        
    rgb_path = rgb_matches[0]
    
    # Load mask and RGB
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    
    # Resize RGB to match mask shape
    h, w = mask.shape
    rgb_resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    
    # Create overlay
    overlay = rgb_resized.copy()
    overlay[mask] = (overlay[mask] * 0.4 + np.array([255, 30, 30]) * 0.6).astype(np.uint8)
    
    # Save as side-by-side
    side = np.concatenate([rgb_resized, overlay], axis=1)
    
    out_path = OUT_DIR / f"{idx}_rgb_overlay.jpg"
    Image.fromarray(side).save(out_path, quality=90)
    print(f"Saved {out_path.name}")

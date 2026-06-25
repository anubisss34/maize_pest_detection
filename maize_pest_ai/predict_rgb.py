"""
predict_rgb.py
Loads the natively trained RGB Attention U-Net and outputs detections
overlaid directly on the original Roboflow RGB JPEGs.
"""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import cv2

from transfer_encoder import build_pretrained_unet
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Config ──────────────────────────────────────────────────────────────────
RGB_DIR = Path("C:/Users/Lenova/Documents/seg_pest/roboflow_upload")
WEIGHTS = "checkpoints/best_unet_rgb.pth"
PRETRAINED = "pretrained_encoder.pth"
OUT_DIR = Path("C:/Users/Lenova/Documents/seg_pest/predictions_rgb")
OUT_DIR.mkdir(exist_ok=True)
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

TARGET_INDICES = ["0011", "0014", "0016", "0042"]

# ── Load Model ──────────────────────────────────────────────────────────────
model = build_pretrained_unet(PRETRAINED if Path(PRETRAINED).exists() else None, 
                              in_channels=3, num_classes=2, num_classifier_classes=4)
model.to(DEVICE)
state_dict = torch.load(WEIGHTS, map_location=DEVICE, weights_only=False)
model.load_state_dict(state_dict)
model.eval()

transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

for idx in TARGET_INDICES:
    img_path = RGB_DIR / f"{idx}.jpg"
    if not img_path.exists():
        continue
        
    print(f"Predicting {img_path.name}...")
    
    # Load and transform
    rgb = np.array(Image.open(img_path).convert("RGB"))
    aug = transform(image=rgb)
    tensor = aug["image"].unsqueeze(0).to(DEVICE)
    
    # TTA Inference (Pass 1: Normal, Pass 2: Flipped)
    with torch.no_grad():
        # Pass 1
        preds1 = model(tensor)
        probs1 = torch.softmax(preds1, dim=1)[0, 1]
        
        # Pass 2: Flip horizontal
        tensor_flipped = torch.flip(tensor, dims=[3])
        preds2 = model(tensor_flipped)
        probs2 = torch.softmax(preds2, dim=1)[0, 1]
        probs2 = torch.flip(probs2, dims=[1]) # flip probs back
        
        # Average
        probs = (probs1 + probs2) / 2.0
        
    # Binarize with the aggressive threshold that the user preferred
    mask = (probs > 0.15).cpu().numpy().astype(np.uint8)
    
    # Create overlay
    overlay = rgb.copy()
    
    # Paint red where mask is 1
    red_layer = np.zeros_like(rgb)
    red_layer[:, :, 0] = 255
    red_layer[:, :, 1] = 50
    red_layer[:, :, 2] = 50
    
    cv2.addWeighted(overlay, 1.0, red_layer, 0.5, 0, overlay, dtype=cv2.CV_8U)
    
    # Actually, apply it only to masked regions
    final_output = rgb.copy()
    pest_areas = mask == 1
    final_output[pest_areas] = overlay[pest_areas]
    
    # Concat side by side
    side_by_side = np.concatenate([rgb, final_output], axis=1)
    
    out_path = OUT_DIR / f"{idx}_pred.jpg"
    Image.fromarray(side_by_side).save(out_path, quality=90)
    print(f"  --> Saved {out_path.name}")

"""
train_rgb_resume.py
Resumes training from the best checkpoint to force tighter convergence.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_rgb import RGBPestDataset
from transfer_encoder import build_pretrained_unet
from utils.losses import DiceFocalLoss

# ── Config ──────────────────────────────────────────────────────────────────
RGB_DIR    = "C:/Users/Lenova/Documents/seg_pest/roboflow_upload"
MASK_DIR   = "C:/Users/Lenova/Documents/seg_pest/data/masks/10m"
CHECKPOINT = "checkpoints/best_unet_rgb.pth"
SAVE_PATH  = "checkpoints/best_unet_rgb.pth"
LOG_FILE   = "training_log_rgb_stage2.txt"
IMAGE_SIZE = 512
BATCH_SIZE = 4
EPOCHS     = 60
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ── Dataset ─────────────────────────────────────────────────────────────────
train_ds = RGBPestDataset(RGB_DIR, MASK_DIR, split="train", img_size=IMAGE_SIZE)
val_ds   = RGBPestDataset(RGB_DIR, MASK_DIR, split="val", img_size=IMAGE_SIZE)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── Model ───────────────────────────────────────────────────────────────────
print(f"Loading checkpoint {CHECKPOINT} for extended training...")
model = build_pretrained_unet(None, in_channels=3, num_classes=2, num_classifier_classes=4)
model.to(DEVICE)
state_dict = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
model.load_state_dict(state_dict)

# ── Loss & Optimizer ────────────────────────────────────────────────────────
criterion = DiceFocalLoss(focal_alpha=0.85, focal_gamma=2.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4) # Lower LR for late-stage
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

# ── Training ────────────────────────────────────────────────────────────────
# Load previous best IoU or start fresh metric
best_iou = 0.1924
log_lines = []

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    train_loss = 0.0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        preds = model(imgs)
        if masks.dim() > 3:
            masks = masks.squeeze(1)
        loss = criterion(preds, masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        
    train_loss /= len(train_loader)
    
    # Validate
    model.eval()
    inter = 0.0
    union = 0.0
    
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            preds = model(imgs)
            
            probs = torch.softmax(preds, dim=1)[:, 1]
            pred_labels = (probs > 0.3).long()
            
            inter += ((pred_labels == 1) & (masks == 1)).sum().item()
            union += ((pred_labels == 1) | (masks == 1)).sum().item()
            
    iou = inter / (union + 1e-6)
    
    log = f"[RESUME] Epoch [{epoch:02d}/{EPOCHS}]  Loss: {train_loss:.4f}  |  Pest IoU: {iou:.4f}"
    print(log)
    log_lines.append(log)
    
    scheduler.step()
        
    if iou > best_iou:
        best_iou = iou
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  --> Saved NEW best model (IoU: {best_iou:.4f})")
        log_lines[-1] += f"  (BEST IoU)"

Path(LOG_FILE).write_text("\n".join(log_lines))
print(f"Stage 2 Training complete. Best IoU: {best_iou:.4f}")

"""
train_rgb.py
Trains the ResNet34 Attention U-Net purely on the aligned RGB dataset.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_rgb import RGBPestDataset
from transfer_encoder import build_pretrained_unet, freeze_encoder, unfreeze_all
from utils.losses import DiceFocalLoss

# ── Config ──────────────────────────────────────────────────────────────────
RGB_DIR    = "C:/Users/Lenova/Documents/seg_pest/roboflow_upload"
MASK_DIR   = "C:/Users/Lenova/Documents/seg_pest/data/masks/10m"
PRETRAINED = "pretrained_encoder.pth"
SAVE_PATH  = "checkpoints/best_unet_rgb.pth"
LOG_FILE   = "training_log_rgb.txt"
IMAGE_SIZE = 512
BATCH_SIZE = 4
EPOCHS     = 40
LR_FROZEN  = 3e-4
FREEZE_UNTIL_EPOCH = 15
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

Path("checkpoints").mkdir(exist_ok=True)

# ── Dataset ─────────────────────────────────────────────────────────────────
train_ds = RGBPestDataset(RGB_DIR, MASK_DIR, split="train", img_size=IMAGE_SIZE)
val_ds   = RGBPestDataset(RGB_DIR, MASK_DIR, split="val", img_size=IMAGE_SIZE)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"RGB Dataset: Train={len(train_ds)}, Val={len(val_ds)}")

# ── Model ───────────────────────────────────────────────────────────────────
if Path(PRETRAINED).exists():
    print(f"Loading pretrained encoder from {PRETRAINED}")
    model = build_pretrained_unet(PRETRAINED, in_channels=3, num_classes=2,
                                  num_classifier_classes=4)
    freeze_encoder(model)
    frozen_stage = True
else:
    print("WARNING: No pretrained encoder found — training from scratch.")
    from models.attention_unet import AttentionUNet
    model = AttentionUNet(in_channels=3, num_classes=2)
    frozen_stage = False

model = model.to(DEVICE)

# ── Loss & Optimizer ────────────────────────────────────────────────────────
criterion = DiceFocalLoss(focal_alpha=0.85, focal_gamma=2.0)

optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=LR_FROZEN, weight_decay=1e-4)
scheduler = None

# ── Training ────────────────────────────────────────────────────────────────
best_iou = 0.0
log_lines = []

for epoch in range(1, EPOCHS + 1):
    # Transition to full fine-tuning
    if frozen_stage and epoch == FREEZE_UNTIL_EPOCH:
        unfreeze_all(model)
        frozen_stage = False
        # Add the unfrozen parameters to the optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS - FREEZE_UNTIL_EPOCH, eta_min=1e-6)
        print(f"\n[Epoch {epoch}] Switched to full fine-tuning")
    
    # Train
    model.train()
    train_loss = 0.0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        preds = model(imgs)
        # Squeeze the channel dimension of masks if present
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
    
    stage = "FROZEN" if frozen_stage else "FULL"
    log = f"[{stage}] Epoch [{epoch:02d}/{EPOCHS}]  Loss: {train_loss:.4f}  |  Pest IoU: {iou:.4f}"
    print(log)
    log_lines.append(log)
    
    if scheduler:
        scheduler.step()
        
    if iou > best_iou:
        best_iou = iou
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  --> Saved best model (IoU: {best_iou:.4f})")
        log_lines[-1] += f"  (BEST IoU)"

Path(LOG_FILE).write_text("\n".join(log_lines))
print(f"Training complete. Best IoU: {best_iou:.4f}")

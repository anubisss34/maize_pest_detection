"""
train_classifier.py  —  Phase 4b
Train ResNet34 disease classifier on Kaggle maize disease dataset.
Saves encoder weights to pretrained_encoder.pth for transfer to U-Net.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split, Subset
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
import json

# ── Config ─────────────────────────────────────────────────────────
DATA_DIR   = "pest_classification/data"   # your folder name
SAVE_PATH  = "pretrained_encoder.pth"
EPOCHS     = 20
BATCH_SIZE = 32
LR         = 1e-4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")

# ── Transforms ─────────────────────────────────────────────────────
train_transform = T.Compose([
    T.Resize((256, 256)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
val_transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── Dataset ────────────────────────────────────────────────────────
# Find the actual class directories (handle nested folder if needed)
data_path = Path(DATA_DIR)
# If dataset has train/valid split already, use train directly
if (data_path / "train").exists():
    train_path = data_path / "train"
    val_path   = data_path / "valid" if (data_path / "valid").exists() else None
    full_train = ImageFolder(str(train_path), transform=train_transform)
    if val_path:
        full_val = ImageFolder(str(val_path), transform=val_transform)
        train_loader = DataLoader(full_train, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(full_val,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        print(f"Using pre-split dataset. Train: {len(full_train)}, Val: {len(full_val)}")
    else:
        val_size = int(0.2 * len(full_train))
        train_ds, val_ds = random_split(full_train, [len(full_train) - val_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
else:
    full_ds  = ImageFolder(str(data_path), transform=train_transform)
    val_size = int(0.2 * len(full_ds))
    train_ds, val_ds = random_split(full_ds, [len(full_ds) - val_size, val_size])
    val_ds.dataset.transform = val_transform
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    full_train = full_ds

NUM_CLASSES = len(full_train.classes)
print(f"Classes ({NUM_CLASSES}): {full_train.classes}")

# Save class names for reference
with open("class_names.json", "w") as f:
    json.dump(full_train.class_to_idx, f, indent=2)

# ── Model — ResNet34 ───────────────────────────────────────────────
model    = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(512, NUM_CLASSES)
model    = model.to(DEVICE)

# Class weights: up-weight smaller classes
class_counts  = [len(list((data_path if not (data_path / "train").exists() else data_path / "train").glob(f"{c}/*")))
                 for c in full_train.classes]
max_count     = max(class_counts)
class_weights = torch.tensor([max_count / c for c in class_counts], dtype=torch.float32).to(DEVICE)
print(f"Class counts: {dict(zip(full_train.classes, class_counts))}")
print(f"Class weights: {dict(zip(full_train.classes, class_weights.cpu().tolist()))}")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

# ── Training loop ──────────────────────────────────────────────────
best_acc = 0.0

for epoch in range(EPOCHS):
    # Train
    model.train()
    correct = total = train_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        correct    += (out.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    train_acc = correct / total * 100

    # Validate
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out     = model(imgs)
            correct += (out.argmax(1) == labels).sum().item()
            total   += labels.size(0)
    val_acc = correct / total * 100
    scheduler.step()

    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
          f"Loss: {train_loss/len(train_loader):.4f} | "
          f"Train Acc: {train_acc:.1f}% | "
          f"Val Acc: {val_acc:.1f}%")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  --> Saved best model (Val Acc: {best_acc:.1f}%)")

print(f"\nPretraining complete! Best val accuracy: {best_acc:.1f}%")
print(f"Weights saved to: {SAVE_PATH}")

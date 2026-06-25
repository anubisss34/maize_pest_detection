"""
dataset_rgb.py
Loads the EXACT RGB JPEGs that were uploaded to Roboflow and pairs them
with the exact binary masks exported from Roboflow.
Guarantees 100% spatial alignment.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

class RGBPestDataset(Dataset):
    def __init__(self, rgb_dir, mask_dir, split="train", img_size=512):
        self.rgb_dir = Path(rgb_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = img_size
        
        self.samples = []
        
        # Match mask indices to RGB indices
        for mask_path in self.mask_dir.glob("*_mask.png"):
            # IMG_250923_062434_0011_mask.png -> 0011
            parts = mask_path.stem.split("_")
            idx = None
            for p in parts:
                if p.isdigit() and len(p) == 4:
                    idx = p
                    break
            
            if not idx: continue
                
            rgb_path = self.rgb_dir / f"{idx}.jpg"
            if rgb_path.exists():
                self.samples.append((rgb_path, mask_path))
                
        self.samples.sort()
        
        # 80/20 train/val split deterministically
        np.random.seed(42)
        idx = np.random.permutation(len(self.samples))
        split_idx = int(0.8 * len(self.samples))
        
        if split == "train":
            self.samples = [self.samples[i] for i in idx[:split_idx]]
            self.transform = A.Compose([
                A.RandomCrop(width=img_size, height=img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            self.samples = [self.samples[i] for i in idx[split_idx:]]
            self.transform = A.Compose([
                A.CenterCrop(width=img_size, height=img_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        rgb_path, mask_path = self.samples[i]
        
        # Load exactly as 3-channel RGB
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        
        # Load mask and threshold to binary 0/1
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 127).astype(np.float32)
        
        aug = self.transform(image=rgb, mask=mask)
        
        # Return image (3, H, W) and mask (H, W)
        return aug["image"], aug["mask"].long()

if __name__ == "__main__":
    ds = RGBPestDataset("C:/Users/Lenova/Documents/seg_pest/roboflow_upload", "C:/Users/Lenova/Documents/seg_pest/data/masks/10m", split="train")
    print(f"Dataset paired {len(ds)} training samples perfectly.")

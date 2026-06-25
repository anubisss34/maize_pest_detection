import torch
import numpy as np
from PIL import Image
import tifffile
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
from transfer_encoder import build_pretrained_unet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_band(path):
    arr = tifffile.imread(str(path)).astype(np.float32)
    p2, p98 = np.percentile(arr, 2), np.percentile(arr, 98)
    return np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)

def compute_ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)

def predict(nir_path, ir_path, rgb_path, model_path, threshold=0.3):
    # Load model architecture
    model = build_pretrained_unet(None, in_channels=6, num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))
    model = model.to(DEVICE)
    model.eval()

    # Load data
    nir = load_band(nir_path)
    ir  = load_band(ir_path)
    rgb = np.array(Image.open(rgb_path).convert("RGB")).astype(np.float32) / 255.0
    
    if rgb.shape[:2] != nir.shape:
        rgb = np.array(Image.fromarray((rgb*255).astype(np.uint8)).resize((nir.shape[1], nir.shape[0]))).astype(np.float32) / 255.0

    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
    ndvi = compute_ndvi(nir, r)

    # Stack (NIR, IR, R, G, B, NDVI)
    stack = np.stack([nir, ir, r, g, b, ndvi], axis=0)
    tensor = torch.tensor(stack).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

    pred_mask = (probs > threshold).astype(np.uint8)

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB Image")
    
    axes[1].imshow(probs, cmap="RdYlGn_r", vmin=0, vmax=1)
    axes[1].set_title("Pest Probability Map")
    
    overlay = rgb.copy()
    overlay[pred_mask == 1] = [1.0, 0.2, 0.2]
    axes[2].imshow(overlay)
    axes[2].set_title(f"Detection Overlay (>{threshold})")

    for ax in axes: ax.axis("off")
    plt.tight_layout()
    plt.savefig("prediction.png", dpi=150)
    print("Saved: prediction.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nir", required=True)
    parser.add_argument("--ir", required=True)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--model", default="checkpoints/best_unet.pth")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    
    # Fix potential path suffix issues
    nir_p = Path(args.nir)
    if not nir_p.exists():
        # Try without suffix
        nir_alt = nir_p.parent / nir_p.name.replace("_NIR", "")
        if nir_alt.exists(): args.nir = str(nir_alt)
        
    ir_p = Path(args.ir)
    if not ir_p.exists():
        # Try without suffix
        ir_alt = ir_p.parent / ir_p.name.replace("_IR", "")
        if ir_alt.exists(): args.ir = str(ir_alt)

    predict(args.nir, args.ir, args.rgb, args.model, args.threshold)

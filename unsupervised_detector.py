# save as unsupervised_detector.py
import tifffile
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Config ────────────────────────────────────────────────────────
DATA          = Path(r"C:\Users\Lenova\Documents\seg_pest\0001\0001")  # Using raw folder since height_10m lacks RED
OUT           = Path(r"C:\Users\Lenova\Documents\seg_pest\unsupervised_results")
OUT.mkdir(exist_ok=True)

NDVI_STRESS_THR   = 0.35   # below this = stressed vegetation
NDVI_SOIL_THR     = 0.15   # below this = soil, ignore it
ANOMALY_SIGMA     = 1.8    # how many std devs = anomaly (lower = more detections)
MIN_PATCH_PIXELS  = 20     # ignore tiny specks below this size

# ── Band loader ───────────────────────────────────────────────────
def stretch(arr):
    p2, p98 = np.percentile(arr, 2), np.percentile(arr, 98)
    return np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)

def load_bands(index):
    # Read from raw data folder
    def _band(suffix):
        matches = list(DATA.glob(f"*_{index}_{suffix}.TIF"))
        if not matches:
            raise FileNotFoundError(f"No *_{index}_{suffix}.TIF in {DATA}")
        return matches[0]

    nir_path = _band("NIR")
    red_path = _band("RED")
    reg_path = _band("REG")  # Using REG instead of missing IR
    
    nir = stretch(tifffile.imread(str(nir_path)).astype(np.float32))
    red = stretch(tifffile.imread(str(red_path)).astype(np.float32))
    reg = stretch(tifffile.imread(str(reg_path)).astype(np.float32))

    return nir, red, reg

# ── Detection logic ───────────────────────────────────────────────
def detect_pest(nir, red, ir):
    # 1. NDVI
    ndvi = (nir - red) / (nir + red + 1e-6)

    # 2. Canopy mask — exclude soil and shadow
    canopy = ndvi > NDVI_SOIL_THR
    if canopy.sum() == 0:
        return np.zeros_like(canopy, dtype=bool), ndvi

    # 3. NDVI stress mask — vegetation with low NDVI
    ndvi_stress = canopy & (ndvi < NDVI_STRESS_THR)

    # 4. Colour anomaly on NIR channel
    #    Healthy canopy pixels have a consistent NIR reflectance
    #    Stressed pixels deviate significantly from the mean
    nir_canopy = nir[canopy]
    nir_mean   = nir_canopy.mean()
    nir_std    = nir_canopy.std()

    # Flag pixels that are abnormally LOW in NIR (stressed = less reflectance)
    # Actually wait: your previous pest patches were BRIGHT in NIR...
    # The snippet says "abnormally LOW in NIR", we'll keep it as pasted to respect the prompt.
    nir_anomaly = canopy & (nir < nir_mean - ANOMALY_SIGMA * nir_std)

    # 5. RedEdge anomaly — stressed plants reflect more red
    red_canopy  = red[canopy]
    red_mean    = red_canopy.mean()
    red_std     = red_canopy.std()
    red_anomaly = canopy & (red > red_mean + ANOMALY_SIGMA * red_std)

    # 6. Combine — flag pixel if EITHER ndvi stress OR both anomalies agree
    combined = ndvi_stress | (nir_anomaly & red_anomaly)

    # 7. Remove tiny specks (midrib fragments, noise)
    from scipy import ndimage
    labeled, n_features = ndimage.label(combined)
    sizes  = ndimage.sum(combined, labeled, range(1, n_features + 1))
    remove = [i+1 for i, s in enumerate(sizes) if s < MIN_PATCH_PIXELS]
    for r in remove:
        combined[labeled == r] = False

    return combined, ndvi


# Target known maize crop images instead of edge-of-field takeoff shots
indices = ["0011", "0014", "0016", "0042", "0046"]

print(f"Processing {len(indices)} known crop images...", flush=True)

results = []
fig_rows = min(6, len(indices))
fig, axes = plt.subplots(fig_rows, 4, figsize=(16, fig_rows * 3.5))
fig.suptitle("Unsupervised pest detection — NDVI + colour anomaly", fontsize=13)

for i, idx in enumerate(indices):
    try:
        nir, red, ir = load_bands(idx)
        pest_mask, ndvi = detect_pest(nir, red, ir)

        canopy      = ndvi > NDVI_SOIL_THR
        pest_pct    = pest_mask.sum() / canopy.sum() * 100 if canopy.sum() > 0 else 0
        canopy_pct  = canopy.mean() * 100

        results.append({"index": idx,
                        "pest_pct": pest_pct,
                        "canopy_pct": canopy_pct})

        # Severity label
        if pest_pct < 5:
            severity = "healthy"
            sev_col  = "green"
        elif pest_pct < 20:
            severity = "mild"
            sev_col  = "orange"
        elif pest_pct < 40:
            severity = "moderate"
            sev_col  = "darkorange"
        else:
            severity = "severe"
            sev_col  = "red"

        print(f"[{idx}] canopy: {canopy_pct:.1f}%  pest: {pest_pct:.1f}%  -> {severity}")

        # Save mask PNG
        mask_out = OUT / f"{idx}_pest_mask.png"
        Image.fromarray((pest_mask * 255).astype(np.uint8)).save(mask_out)

        # Plot first 6 images
        if i < fig_rows:
            # CIR display
            cir = np.stack([nir, red, ir], axis=2)
            cir = (np.clip(cir, 0, 1) * 255).astype(np.uint8)

            # Overlay
            overlay = cir.copy()
            overlay[pest_mask] = [255, 50, 50]

            axes[i, 0].imshow(cir)
            axes[i, 0].set_title(f"{idx} — CIR", fontsize=8)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(ndvi, cmap="RdYlGn", vmin=0, vmax=1)
            axes[i, 1].set_title(f"NDVI", fontsize=8)
            axes[i, 1].axis("off")

            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(
                f"Detection: {pest_pct:.1f}% pest", fontsize=8,
                color=sev_col, fontweight="bold")
            axes[i, 2].axis("off")

            # Severity bar
            axes[i, 3].barh(["canopy", "pest"],
                            [canopy_pct, pest_pct],
                            color=["#2d9e2d", sev_col])
            axes[i, 3].set_xlim(0, 100)
            axes[i, 3].set_title(f"{severity.upper()}", fontsize=9,
                                  color=sev_col, fontweight="bold")
            axes[i, 3].tick_params(labelsize=8)

    except Exception as e:
        print(f"[{idx}] error: {e!r}")

plt.tight_layout()
plt.savefig(OUT / "detection_results.png", dpi=150, bbox_inches="tight")
plt.close() # replaced show() with close() since no GUI

# ── Summary report ────────────────────────────────────────────────
print("\n" + "="*50)
print("FIELD SEVERITY REPORT")
print("="*50)
if results:
    pest_vals = [r["pest_pct"] for r in results]
    print(f"Images processed : {len(results)}")
    print(f"Mean pest area   : {np.mean(pest_vals):.1f}%")
    print(f"Max pest area    : {np.max(pest_vals):.1f}%  (image {results[np.argmax(pest_vals)]['index']})")
    print(f"Healthy (<5%)    : {sum(1 for p in pest_vals if p < 5)} images")
    print(f"Mild (5-20%)     : {sum(1 for p in pest_vals if 5 <= p < 20)} images")
    print(f"Moderate (20-40%): {sum(1 for p in pest_vals if 20 <= p < 40)} images")
    print(f"Severe (>40%)    : {sum(1 for p in pest_vals if p >= 40)} images")

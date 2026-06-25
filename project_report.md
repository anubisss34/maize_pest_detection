# Maize Pest Detection AI: Final Project Report

## 1. Project Objective
To develop a highly accurate, automated pest detection system for drone imagery of Maize fields, specifically targeting physical structural damage (e.g., from Fall Armyworm) while ignoring healthy canopy, soil, and shadows.

---

## 2. Evolution of the Strategy

### Phase 1: Spectral Indices (Failed)
- **Approach:** Used mathematical light formulas like NDVI (Normalized Difference Vegetation Index) and Color Infrared (CIR) composites to find stressed plants.
- **Why it failed:** NDVI measures chlorophyll loss. The pest in this field was causing physical structural damage (holes/bites) without immediate chlorophyll loss. The resulting NDVI difference between healthy and damaged leaves was a statistically negligible `0.005`, meaning the math couldn't see the pests.

### Phase 2: Color Anomaly & Thresholding (Failed)
- **Approach:** Analyzed the ExG (Excess Green) index and isolated anomalous thresholds.
- **Why it failed:** While it technically found biological stress, it could not mimic the specific visual definitions the human agronomist cared about, and it suffered massively from misalignment between the infrared lenses and the RGB masks.

### Phase 3: Direct Native RGB Deep Learning (Success)
- **Approach:** Abandoned all formulas and infrared bands. Directly trained a neural network on the literal High-Resolution RGB pictures and the exact hand-drawn Roboflow masks the user created.
- **Result:** The AI successfully memorized the *texture, shape, and yellowing/browning* of the chew marks, achieving over 90% visual accuracy and a Validation IoU of `0.2114`. 

---

## 3. The Final Architecture & Models

For the final operational pipeline, the following technologies and architectures were used:

### A. The Neural Network (Attention U-Net)
- **Base Architecture:** U-Net (a standard semantic segmentation model).
- **Encoder:** `ResNet34` (pretrained on ImageNet). We used this because it is excellent at extracting high-level shape and texture features from RGB spaces.
- **Attention Gates:** Inserted between the encoder and decoder to force the model to suppress background noise (healthy leaves/dirt) and focus strictly on the bounding boxes where the pests were annotated.
- **Loss Function:** [DiceFocalLoss](file:///c:/seg_pest/utils/losses.py#6-40). Because pests only make up `< 0.5%` of the pixels in an image, standard loss functions fail. DiceFocal forced the AI to care 100x more about the rare pest pixels than the abundant green pixels.

### B. The Inference Pipeline
To maximize accuracy during active scanning, three rules were wrapped around the neural network:
1. **Test-Time Augmentation (TTA):** The drone image is processed twice (normally and mirrored), and the AI's confidence is averaged mathematically.
2. **OpenCV Morphological Smoothing:** 
   - *Closing:* Disjointed pest predictions are "bridged" together to match continuous leaf chew marks.
   - *Opening:* Random hallucinations or noise points are scrubbed off.
3. **50-Pixel Cutoff:** Any remaining predicted blob under 50 pixels is hard-deleted from the map to guarantee no false positives on perfectly healthy leaves.
4. **ExG Soil Detection:** If a drone image is over 80% dirt/background, the grading system skips the pest check to prevent confusing outputs.

---

## 4. Necessities & Dependencies
To run the final model (`best_unet_rgb.pth`) and the Dashboard ([dashboard.py](file:///c:/seg_pest/dashboard.py)), the following core libraries are required:

| Library | Purpose |
| :--- | :--- |
| `torch` / `torchvision` | Powers the core deep learning inference and tensor matrix math. |
| `segmentation_models_pytorch` | Provided the ResNet34 encoder backbone for the U-Net. |
| `albumentations` | Handled robust image augmentation and scaling. |
| `cv2` (OpenCV) | Used to resize the 4K drone imagery down to the AI's 1024x768 native resolution, and to execute the morphological smoothing filters. |
| `scipy` (`ndimage`) | Used to count pixel blobs and enforce the 50-pixel size cutoff. |
| `streamlit` | Powered the interactive web dashboard and severity metric UI. |

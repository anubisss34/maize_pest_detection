"""
dashboard.py
Streamlit application for interactive native RGB pest detection.
Run with: streamlit run dashboard.py
"""
import streamlit as st
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import cv2
from scipy import ndimage
import albumentations as A
from albumentations.pytorch import ToTensorV2

from transfer_encoder import build_pretrained_unet
from utils.gps_utils import find_original_gps

# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Maize Pest AI", page_icon="🌽", layout="wide")

WEIGHTS = "checkpoints/best_unet_rgb.pth"
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
RGB_DIR = Path("C:/Users/Lenova/Documents/seg_pest/data/height_10m/RGB")

st.markdown("""
    <style>
    .big-font { font-size:20px !important; font-weight: bold; }
    .pest-metric { color: #ff4b4b; font-size: 24px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# ── Cache Model ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model = build_pretrained_unet(None, in_channels=3, num_classes=2, num_classifier_classes=4)
    model.to(DEVICE)
    try:
        model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE, weights_only=False))
    except Exception as e:
        st.error(f"Failed to load weights from {WEIGHTS}: {e}")
    model.eval()
    return model

@st.cache_resource(show_spinner=False)
def get_transform():
    return A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# ── Inference Logic ─────────────────────────────────────────────────────────
def predict_pest(rgb_image):
    model = load_model()
    transform = get_transform()
    
    # Resize heavily to 1024x768 to match the exact spatial scale the model trained on!
    # (If we pass 4K images natively, the pest holes will be 4x larger than the receptive field)
    orig_shape = rgb_image.shape[:2]
    rgb_resized = cv2.resize(rgb_image, (1024, 768), interpolation=cv2.INTER_AREA)
    
    aug = transform(image=rgb_resized)
    tensor = aug["image"].unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        # TTA Pass 1
        preds1 = model(tensor)
        probs1 = torch.softmax(preds1, dim=1)[0, 1]
        
        # TTA Pass 2
        tensor_flipped = torch.flip(tensor, dims=[3])
        preds2 = model(tensor_flipped)
        probs2 = torch.softmax(preds2, dim=1)[0, 1]
        probs2 = torch.flip(probs2, dims=[1])
        
        probs = (probs1 + probs2) / 2.0
        
    mask = (probs > 0.25).cpu().numpy().astype(np.uint8)
    
    # Mathematical Smoothing (Bridging & Eliminating noise)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    
    # Wiping out specks < 50 pixels
    labeled, n_features = ndimage.label(mask)
    if n_features > 0:
        sizes = ndimage.sum(mask, labeled, range(1, n_features + 1))
        remove_indices = [i + 1 for i, s in enumerate(sizes) if s < 50]
        for r in remove_indices:
            mask[labeled == r] = 0
            
    # Resize the final mask back to the original 4K image dimensions
    mask_full = cv2.resize(mask, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask_full

# ── UI ──────────────────────────────────────────────────────────────────────
st.title("🌽 Maize Pest Detection AI")
st.write("Upload a raw image or select one from your drone dataset. The Deep Learning model will scan the RGB texture for the exact pest damage signatures you proved it can find.")

# Sidebar for controls
with st.sidebar:
    st.header("Input Selection")
    
    input_mode = st.radio("Source", ["Drone Dataset (C:/Users/Lenova/Documents/seg_pest/data/height_10m/RGB/)", "Upload Custom Image"])
    
    if input_mode == "Drone Dataset (C:/Users/Lenova/Documents/seg_pest/data/height_10m/RGB/)":
        if RGB_DIR.exists():
            files = sorted(list(RGB_DIR.glob("*.tif")) + list(RGB_DIR.glob("*.jpg")))
            file_names = [f.name for f in files]
            selected_file = st.selectbox("Select Drone Image:", file_names)
            image_path = RGB_DIR / selected_file if selected_file else None
        else:
            st.error(f"Directory {RGB_DIR} not found.")
            image_path = None
    else:
        uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "tif"])
        image_path = "UPLOADED" if uploaded_file else None

# Main panel
if image_path:
    # Load image safely
    if input_mode == "Upload Custom Image":
        if uploaded_file:
            pil_img = Image.open(uploaded_file).convert("RGB")
            rgb_img = np.array(pil_img)
    else:
        pil_img = Image.open(image_path).convert("RGB")
        rgb_img = np.array(pil_img)
        
    st.write("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Raw RGB Image")
        st.image(rgb_img, use_column_width=True)
        
    st.sidebar.markdown("---")
    if st.sidebar.button("🚀 Analyze Field", type="primary"):
        with st.spinner("Running Native RGB Attention U-Net..."):
            mask = predict_pest(rgb_img)
            
            # Create red overlay directly
            overlay = rgb_img.copy()
            red_layer = np.zeros_like(rgb_img)
            red_layer[:, :, 0] = 255
            red_layer[:, :, 1] = 50
            red_layer[:, :, 2] = 50
            
            # Blend
            cv2.addWeighted(overlay, 1.0, red_layer, 0.5, 0, overlay)
            
            # Apply only to masked pixels
            final_output = rgb_img.copy()
            pest_areas = mask == 1
            final_output[pest_areas] = overlay[pest_areas]
            
            # Metric
            total_pixels = rgb_img.shape[0] * rgb_img.shape[1]
            pest_pixels = np.sum(pest_areas)
            severity = (pest_pixels / total_pixels) * 100
            
            # Calculate Canopy Ratio to detect soil/background vs crop
            R = rgb_img[:, :, 0].astype(np.float32)
            G = rgb_img[:, :, 1].astype(np.float32)
            B = rgb_img[:, :, 2].astype(np.float32)
            exg = 2 * G - R - B
            canopy_mask = exg > 15
            canopy_ratio = np.sum(canopy_mask) / total_pixels
            
            with col2:
                st.subheader("AI Detection Map")
                st.image(final_output, use_column_width=True)
                
            st.markdown("### Analysis Results")
            st.markdown(f"**Total Pest Coverage (Severity):** <span class='pest-metric'>{severity:.2f}%</span>", unsafe_allow_html=True)
            
            # Visual Representation of Severity
            # Cap the visual scale at 5% damage (which is severe for this field)
            safe_severity_visual = min((severity / 5.0) * 100, 100) 
            bar_color = "#28a745" if severity < 0.1 else "#ffce45" if severity < 1.0 else "#ff4b4b"
            st.markdown(f"""
                <div style="background-color: #444; border-radius: 8px; width: 100%; height: 20px; margin-top: 5px; margin-bottom: 20px;">
                    <div style="background-color: {bar_color}; width: {safe_severity_visual}%; height: 100%; border-radius: 8px; transition: width 0.5s;"></div>
                </div>
            """, unsafe_allow_html=True)
            
            # Smart logic to prevent calling dirt "Healthy Crop"
            if canopy_ratio < 0.20:
                st.info(f"🌾 Mostly Soil/Background detected (Canopy cover: {canopy_ratio*100:.1f}%). No pests detected.")
            elif severity == 0.0:
                st.success("Healthy Maize Field (No pests detected).")
            elif severity < 0.1:
                st.success("Healthy Maize Field (Negligible/No active pests detected).")
            elif severity < 1.0:
                st.warning("Mild pest damage detected in foliage.")
            else:
                st.error("Moderate to Severe pest damage detected!")
                
            # --- Location / GPS Mapping ---
            st.markdown("---")
            st.markdown("### Image Location")
            
            # Determine filename to look up
            lookup_name = None
            if input_mode == "Upload Custom Image" and uploaded_file is not None:
                lookup_name = uploaded_file.name
            elif image_path and image_path != "UPLOADED":
                lookup_name = image_path.name
                
            gps_coords = find_original_gps(lookup_name) if lookup_name else None
            
            if gps_coords:
                lat, lon = gps_coords
                st.success(f"📍 Location Coordinates: **Latitude {lat:.6f}, Longitude {lon:.6f}**")
            else:
                st.info("📍 Location metadata unavailable for this image.")
else:
    st.info("Please select or upload an image from the sidebar.")


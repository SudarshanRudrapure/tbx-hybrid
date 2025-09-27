# deployment/app_streamlit.py

import sys
import os

# Add project root to PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

from src.model import HybridDeiTResNet
from src.data_loader import get_transforms
from src.gradcam import GradCAM

# ------------------------------
# Settings
# ------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = "checkpoints/best.pth"
CLASS_NAMES = ["Healthy", "Non-TB", "Tuberculosis"]  # ✅ 3 classes

# ------------------------------
# Load Model
# ------------------------------
@st.cache_resource
def load_model():
    model = HybridDeiTResNet(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE).eval()
    return model

# ------------------------------
# Grad-CAM Function
# ------------------------------
def generate_gradcam(model, image_pil):
    transform = get_transforms("val")
    img_tensor = transform(image=np.array(image_pil))["image"].unsqueeze(0).to(DEVICE)

    # ✅ Target CNN last conv layer
    target_layer = model.cnn.layer4[-1].conv2
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam.generate_cam(img_tensor)

    # Convert image to numpy
    img_cv = np.array(image_pil.convert("RGB"))
    heatmap = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_cv, 0.5, heatmap, 0.5, 0)

    return overlay

# ------------------------------
# Streamlit UI
# ------------------------------
def main():
    st.title("🫁 Tuberculosis Detection with Hybrid DeiT-ResNet")
    st.write("Upload a chest X-ray to predict **Healthy**, **Non-TB**, or **Tuberculosis**, with Grad-CAM explainability.")

    uploaded_file = st.file_uploader("Upload Chest X-ray", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert("RGB")
        st.image(image_pil, caption="Uploaded X-ray", use_container_width=True)  # ✅ Fixed

        model = load_model()

        # Prediction
        transform = get_transforms("val")
        img_tensor = transform(image=np.array(image_pil))["image"].unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

        pred_class = CLASS_NAMES[np.argmax(probs)]
        st.subheader(f"Prediction: **{pred_class}**")
        for i, cls in enumerate(CLASS_NAMES):
            st.write(f"{cls}: {probs[i]*100:.2f}%")

        # Grad-CAM
        st.subheader("Grad-CAM Heatmap")
        overlay = generate_gradcam(model, image_pil)
        st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)  # ✅ Fixed


if __name__ == "__main__":
    main()

# src/gradcam_batch.py
import os
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

# ✅ Correct imports (match your repo structure)
from model import HybridDeiTResNet
from data_loader import get_transforms
from gradcam import GradCAM


def visualize_and_save(image_path, model, device, save_dir="outputs/gradcam_batch"):
    os.makedirs(save_dir, exist_ok=True)

    try:
        # Always open and convert to RGB
        image_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to open image {image_path}: {e}")

    # Preprocess image
    transforms = get_transforms("val")
    image_tensor = transforms(image=np.array(image_pil))["image"].unsqueeze(0).to(device)

    # ✅ Grad-CAM on ResNet last conv layer (consistent with gradcam.py)
    target_layer = model.cnn.layer4[-1].conv2
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate_cam(image_tensor)

    # Convert to heatmap overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    img_cv = np.array(image_pil)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

    # Resize heatmap if needed
    if heatmap.shape[:2] != img_cv.shape[:2]:
        heatmap = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))

    overlay = cv2.addWeighted(img_cv, 0.5, heatmap, 0.5, 0)

    # Save result
    filename = os.path.basename(image_path)
    save_path = os.path.join(save_dir, f"gradcam_{filename}")
    cv2.imwrite(save_path, overlay)
    return save_path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ✅ Load model
    model = HybridDeiTResNet(num_classes=3).to(device)  # match your training (3 classes!)

    # ✅ Load checkpoint with strict=False to avoid classifier mismatch
    state_dict = torch.load("checkpoints/best.pth", map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"ℹ️ Missing keys: {missing}")
    print(f"ℹ️ Unexpected keys: {unexpected}")

    model.eval()

    # ✅ Load validation CSV
    val_csv = "data/processed/val.csv"
    val_df = pd.read_csv(val_csv)

    # Standardize column name
    if "image_path" in val_df.columns:
        val_df.rename(columns={"image_path": "path"}, inplace=True)
    elif "filename" in val_df.columns:
        val_df.rename(columns={"filename": "path"}, inplace=True)
    elif "image" in val_df.columns:
        val_df.rename(columns={"image": "path"}, inplace=True)

    if "path" not in val_df.columns:
        raise ValueError(
            f"❌ val.csv must contain one of these columns: path, image, filename. Found: {val_df.columns.tolist()}"
        )

    print("Generating Grad-CAMs for validation set...")
    save_dir = "outputs/gradcam_batch"
    os.makedirs(save_dir, exist_ok=True)

    for i in tqdm(range(len(val_df))):
        img_path = val_df.iloc[i]["path"]

        # If path is relative, prepend data/raw
        if not os.path.isabs(img_path):
            img_path = os.path.join("data/raw", img_path)

        try:
            save_path = visualize_and_save(img_path, model, device, save_dir=save_dir)
        except Exception as e:
            print(f"⚠️ Skipped {img_path} due to error: {e}")
            continue

    print(f"✅ Batch Grad-CAMs saved in {save_dir}/")


if __name__ == "__main__":
    main()

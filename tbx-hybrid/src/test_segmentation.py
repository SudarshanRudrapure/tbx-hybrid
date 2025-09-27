# src/test_segmentation.py
import cv2
import os
from segmentation import load_unet, segment_mask

device = "cpu"
model = load_unet(device)

# ✅ Directory containing TB images
tb_dir = r"C:\Users\sudar\OneDrive\Documents\tbx11k\TB_Chest_Radiography_Database\Tuberculosis"

# ✅ Pick first available image file
files = [f for f in os.listdir(tb_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
if not files:
    raise FileNotFoundError(f"No images found in {tb_dir}")

img_path = os.path.join(tb_dir, files[0])
print("Using image:", img_path)

# Read image
image = cv2.imread(img_path)
if image is None:
    raise FileNotFoundError(f"Could not read image at {img_path}")

# Run segmentation
mask = segment_mask(model, image, device)
print("✅ Segmentation mask shape:", mask.shape)

# Save just the mask
cv2.imwrite("lung_mask.png", mask)

# Create overlay (mask applied on top of image in red)
overlay = image.copy()
overlay[mask > 0] = (0, 0, 255)
cv2.imwrite("lung_overlay.png", overlay)

print("✅ Saved outputs: lung_mask.png and lung_overlay.png")

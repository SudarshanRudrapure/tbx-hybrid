# src/gradcam.py

import torch
import cv2
import numpy as np
from PIL import Image
from src.data_loader import get_transforms


class GradCAM:
    def __init__(self, model, target_layer):
        """
        Grad-CAM implementation.
        Args:
            model: The neural network model.
            target_layer: A specific layer (e.g., model.cnn.layer4[-1].conv2).
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_layers()

    def hook_layers(self):
        """Attach hooks to capture gradients and activations."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_tensor, class_idx=None):
        """
        Generate the Grad-CAM heatmap.
        Args:
            input_tensor: Preprocessed image tensor (1, C, H, W).
            class_idx: Class index to visualize (default = predicted class).
        """
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()

        # Compute CAM
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = torch.relu(cam).cpu().numpy()

        # Normalize to [0, 1]
        cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ------------------------------
# Standalone test (optional)
# ------------------------------
if __name__ == "__main__":
    import os
    from src.model import HybridDeiTResNet

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CHECKPOINT_PATH = "checkpoints/best.pth"
    CLASS_NAMES = ["Healthy", "Non-TB", "Tuberculosis"]

    # Load model
    model = HybridDeiTResNet(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE).eval()

    # Test image path (replace with your own)
    test_image_path = "sample_images/healthy1.jpg"
    image_pil = Image.open(test_image_path).convert("RGB")

    # Transform
    transform = get_transforms("val")
    img_tensor = transform(image=np.array(image_pil))["image"].unsqueeze(0).to(DEVICE)

    # Grad-CAM
    target_layer = model.cnn.layer4[-1].conv2
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate_cam(img_tensor)

    # Overlay heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    img_cv = np.array(image_pil)
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)

    heatmap = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
    overlay = cv2.addWeighted(img_cv, 0.5, heatmap, 0.5, 0)

    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/gradcam_test.png", overlay)
    print("✅ Grad-CAM saved at outputs/gradcam_test.png")

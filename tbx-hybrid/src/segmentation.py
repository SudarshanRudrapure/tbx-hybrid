# src/segmentation.py
import torch
import segmentation_models_pytorch as smp
import numpy as np
import cv2

def load_unet(device='cpu'):
    """
    Loads a pretrained U-Net model (resnet34 backbone).
    Note: You need pretrained lung mask weights, otherwise this will be a random model.
    """
    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights='imagenet',
        in_channels=3,
        classes=1
    )
    model.to(device).eval()
    return model

def segment_mask(model, image, device='cpu'):
    """
    Run segmentation on a given image.
    image: HxWx3 numpy array (uint8)
    Returns: binary mask (0 or 255)
    """
    img = cv2.resize(image, (256, 256)) / 255.0
    inp = torch.tensor(img.transpose(2,0,1)).unsqueeze(0).float().to(device)
    with torch.no_grad():
        out = model(inp)
        mask = torch.sigmoid(out).cpu().numpy()[0,0]
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    return (mask > 0.5).astype('uint8') * 255

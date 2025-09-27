# src/test_model.py
import torch
from model import HybridDeiTResNet

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # create model
    model = HybridDeiTResNet(num_classes=3).to(device)
    model.eval()

    # dummy input (batch of 2 RGB images, 224x224)
    x = torch.randn(2, 3, 224, 224).to(device)

    # forward pass
    with torch.no_grad():
        out = model(x)

    print("Output shape:", out.shape)  # should be [2, 3]

if __name__ == "__main__":
    main()

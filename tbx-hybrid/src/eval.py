# src/eval.py
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score, accuracy_score
)
from sklearn.utils.multiclass import unique_labels
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

from data_loader import TBXDataset, get_transforms
from model import HybridDeiTResNet


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load test CSV
    test_df = pd.read_csv("data/processed/test.csv")

    # Test dataset
    test_dataset = TBXDataset(test_df, "data/raw", transforms=get_transforms("val"))
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Load model
    model = HybridDeiTResNet(num_classes=3)  # trained with 3 classes
    model.load_state_dict(torch.load("checkpoints/best.pth", map_location=device))
    model.to(device).eval()

    # Evaluation loop
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # 🔹 Auto-detect actual classes in this dataset
    labels_present = unique_labels(all_labels, all_preds)
    class_names_map = {0: "Normal", 1: "Tuberculosis", 2: "Other"}
    class_names = [class_names_map[i] for i in labels_present]

    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=labels_present)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png")
    print("✅ Confusion matrix saved to outputs/confusion_matrix.png")

    # Extra metrics
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    print(f"\nOverall Accuracy: {acc:.4f}")
    print(f"Precision (weighted): {prec:.4f}")
    print(f"Recall (weighted): {rec:.4f}")
    print(f"F1-score (weighted): {f1:.4f}")

    # ROC AUC (only if more than 1 class present)
    if len(labels_present) > 1:
        try:
            auc = roc_auc_score(all_labels, all_probs[:, labels_present], multi_class="ovr")
            print(f"AUC (OvR): {auc:.4f}")
        except Exception as e:
            print(f"⚠️ AUC calculation skipped: {e}")

    # Sensitivity and Specificity (binary case only)
    if len(labels_present) == 2:
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn + 1e-6)
        specificity = tn / (tn + fp + 1e-6)
        print(f"Sensitivity (Recall for positive): {sensitivity:.4f}")
        print(f"Specificity (Recall for negative): {specificity:.4f}")


if __name__ == "__main__":
    main()

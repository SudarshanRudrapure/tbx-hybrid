# src/train.py
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_loader import TBXDataset, get_transforms
from model import HybridDeiTResNet
import pandas as pd
from tqdm import tqdm
import os

def train_epoch(model, loader, opt, criterion, device):
    model.train()
    loss_avg = 0
    preds, trues = [], []
    for imgs, labels in tqdm(loader, desc="Training"):
        imgs, labels = imgs.to(device), labels.to(device)
        opt.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        opt.step()
        loss_avg += loss.item()
        preds += out.argmax(1).detach().cpu().tolist()
        trues += labels.detach().cpu().tolist()
    return loss_avg / len(loader), preds, trues

def eval_epoch(model, loader, criterion, device):
    model.eval()
    preds, trues = [], []
    losses = 0
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Validating"):
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            losses += criterion(out, labels).item()
            preds += out.argmax(1).cpu().tolist()
            trues += labels.cpu().tolist()
    return losses / len(loader), preds, trues

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # ✅ Load CSV splits (make sure you have created these first)
    train_df = pd.read_csv("data/processed/train.csv")
    val_df   = pd.read_csv("data/processed/val.csv")

    train_ds = TBXDataset(train_df, "data/raw", transforms=get_transforms("train", size=224))
    val_ds   = TBXDataset(val_df, "data/raw", transforms=get_transforms("val", size=224))

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

    model = HybridDeiTResNet(num_classes=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    os.makedirs("checkpoints", exist_ok=True)
    best_val_acc = 0

    for epoch in range(1, 4):  # ⚡ Run 5 epochs first, later increase
        print(f"\nEpoch {epoch}")
        train_loss, train_preds, train_trues = train_epoch(model, train_loader, opt, criterion, device)
        val_loss, val_preds, val_trues = eval_epoch(model, val_loader, criterion, device)

        val_acc = accuracy_score(val_trues, val_preds)
        val_prec = precision_score(val_trues, val_preds, average="macro")
        val_rec = recall_score(val_trues, val_preds, average="macro")
        val_f1 = f1_score(val_trues, val_preds, average="macro")

        print(f"Train loss={train_loss:.4f} | Val loss={val_loss:.4f} | Val Acc={val_acc:.4f}")
        print(f"Precision={val_prec:.4f}, Recall={val_rec:.4f}, F1={val_f1:.4f}")

        if val_acc > best_val_acc:
            torch.save(model.state_dict(), "checkpoints/best.pth")
            print("✅ Saved new best model")
            best_val_acc = val_acc

if __name__ == "__main__":
    main()

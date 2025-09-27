import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Path to your dataset
dataset_dir = r"C:\Users\sudar\OneDrive\Documents\tbx11k\TB_Chest_Radiography_Database"

# Output folder for CSVs
output_dir = "data/raw"
os.makedirs(output_dir, exist_ok=True)

# Class labels
classes = {"Normal": 0, "Tuberculosis": 1}

# Collect all images + labels
data = []
for cls, label in classes.items():
    folder = os.path.join(dataset_dir, cls)
    for fname in os.listdir(folder):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            fpath = os.path.join(folder, fname)
            data.append([fpath, label])

# Create DataFrame
df = pd.DataFrame(data, columns=["image_path", "label"])

# Save labels.csv
df.to_csv(os.path.join(output_dir, "labels.csv"), index=False)

# Split into train/val/test
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(test_df, test_size=0.5, stratify=test_df["label"], random_state=42)

train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

print("✅ Dataset prepared!")
print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

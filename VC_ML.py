# -*- coding: utf-8 -*-
"""
Created on Sat Nov  8 22:19:04 2025

@author: Morteza
"""

"""
mona_lisa_varnish_cleaning.py

Toy example:
- Load Mona Lisa image (clean).
- Simulate varnish by adding a yellow filter.
- Use a subregion where we know both clean and varnished versions
  as training data.
- Train a small CNN to map "yellowed" -> "clean".
- Apply the trained CNN to the whole yellowed image.
"""

import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# 1. Utility functions
# =========================

def load_image(path):
    """Load image as float32 numpy array in [0,1], shape (H, W, 3), RGB."""
    img = Image.open(path).convert("RGB")
    img = np.asarray(img).astype(np.float32) / 255.0
    return img


def save_image(path, img):
    """Save image from numpy array [0,1] or [0,255], shape (H, W, 3), RGB."""
    img = np.clip(img, 0.0, 1.0)
    img_uint8 = (img * 255.0).round().astype(np.uint8)
    Image.fromarray(img_uint8).save(path)


def apply_yellow_varnish(clean_img, strength=0.4):
    """
    Simulate a yellow varnish:
    - slightly darken
    - shift colors toward warm yellow
    clean_img: (H, W, 3) in [0,1]
    """
    # Slight darkening
    dark = clean_img * (1.0 - 0.2 * strength)

    # Yellow tint overlay (R,G high, B lower)
    yellow = np.array([1.0, 0.95, 0.6], dtype=np.float32)

    varnished = (1 - strength) * dark + strength * (dark * yellow)
    return np.clip(varnished, 0.0, 1.0)


def extract_training_region(clean_img, varnished_img):
    """
    Choose a rectangular region as the 'cleaned patch' where we know
    both clean and varnished versions.

    Here we pick a central-ish rectangle based on relative coordinates
    so it works for any Mona Lisa resolution.

    Returns:
        clean_patch, varnished_patch (H_reg, W_reg, 3)
    """
    H, W, _ = clean_img.shape

    # You can tweak these if you want a different region
    x0 = int(0.2 * W)
    x1 = int(0.6 * W)
    y0 = int(0.2 * H)
    y1 = int(0.6 * H)

    clean_patch = clean_img[y0:y1, x0:x1, :]
    varnished_patch = varnished_img[y0:y1, x0:x1, :]

    return clean_patch, varnished_patch


def make_patches(clean_patch, varnished_patch, patch_size=64, stride=32):
    """
    Turn the cleaned region into many small patches for training.

    clean_patch/varnished_patch: (H_reg, W_reg, 3)
    Returns:
        inputs:  (N, 3, patch_size, patch_size)
        targets: (N, 3, patch_size, patch_size)
    """
    H, W, _ = clean_patch.shape
    ps = patch_size

    inputs = []
    targets = []

    for y in range(0, H - ps + 1, stride):
        for x in range(0, W - ps + 1, stride):
            c_patch = clean_patch[y:y+ps, x:x+ps, :]
            v_patch = varnished_patch[y:y+ps, x:x+ps, :]

            # HWC -> CHW
            c_patch_t = np.transpose(c_patch, (2, 0, 1))
            v_patch_t = np.transpose(v_patch, (2, 0, 1))

            inputs.append(v_patch_t)
            targets.append(c_patch_t)

    inputs = np.stack(inputs, axis=0)
    targets = np.stack(targets, axis=0)

    return inputs, targets


# =========================
# 2. Dataset
# =========================

class PatchDataset(Dataset):
    def __init__(self, inputs, targets):
        """
        inputs, targets: numpy arrays (N, 3, H, W), float32 in [0,1]
        """
        self.inputs = torch.from_numpy(inputs).float()
        self.targets = torch.from_numpy(targets).float()

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


# =========================
# 3. CNN Model
# =========================

class SimpleCleaningCNN(nn.Module):
    """
    A small fully convolutional network mapping 3-channel image -> 3-channel image.
    Very simple, but enough for this toy example.
    """
    def __init__(self):
        super(SimpleCleaningCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()  # output in [0,1]
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 4. Training function
# =========================

def train_model(model, dataloader, num_epochs=50, lr=1e-3, device="cpu"):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()   # MAE; could also use MSELoss

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_in, batch_target in dataloader:
            batch_in = batch_in.to(device)
            batch_target = batch_target.to(device)

            optimizer.zero_grad()
            preds = model(batch_in)
            loss = criterion(preds, batch_target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_in.size(0)

        epoch_loss /= len(dataloader.dataset)
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.6f}")

    return model


# =========================
# 5. Apply model to full image
# =========================

def clean_full_image(model, varnished_img, device="cpu", tile_size=256, overlap=32):
    """
    Apply the trained model to the whole varnished image.
    We process it in overlapping tiles to avoid memory issues.

    varnished_img: (H, W, 3) in [0,1]
    returns: cleaned_img (H, W, 3)
    """
    model.to(device)
    model.eval()

    H, W, _ = varnished_img.shape
    ts = tile_size
    ov = overlap

    # Prepare output and weight maps for blending overlapping tiles
    out = np.zeros_like(varnished_img, dtype=np.float32)
    weight = np.zeros((H, W, 1), dtype=np.float32)

    # Tile traversal
    y = 0
    while y < H:
        x = 0
        y_end = min(y + ts, H)
        if y > 0:
            y_start = max(0, y_end - ts)  # adjust for last tiles
        else:
            y_start = y

        while x < W:
            x_end = min(x + ts, W)
            if x > 0:
                x_start = max(0, x_end - ts)
            else:
                x_start = x

            tile = varnished_img[y_start:y_end, x_start:x_end, :]  # Ht, Wt, 3
            tile_t = np.transpose(tile, (2, 0, 1))[np.newaxis, ...]  # 1,3,Ht,Wt

            with torch.no_grad():
                inp = torch.from_numpy(tile_t).float().to(device)
                pred = model(inp).cpu().numpy()[0]  # 3,Ht,Wt

            pred_img = np.transpose(pred, (1, 2, 0))  # Ht,Wt,3

            out[y_start:y_end, x_start:x_end, :] += pred_img
            weight[y_start:y_end, x_start:x_end, :] += 1.0

            x += ts - ov
        y += ts - ov

    cleaned = out / np.maximum(weight, 1e-6)
    return np.clip(cleaned, 0.0, 1.0)


# =========================
# 6. Main
# =========================

def main():
    # -------- CONFIG --------
    image_path = "mona_lisa.png"     # <= put your Mona Lisa path here
    output_dir = "mona_outputs"
    os.makedirs(output_dir, exist_ok=True)

    num_epochs = 20
    batch_size = 16
    patch_size = 64
    stride = 12
    learning_rate = 1e-3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # -------- Load and simulate varnish --------
    clean_img = load_image(image_path)
    varnished_img = apply_yellow_varnish(clean_img, strength=0.5)

    save_image(os.path.join(output_dir, "clean_original.png"), clean_img)
    save_image(os.path.join(output_dir, "varnished.png"), varnished_img)

    # -------- Extract training region --------
    clean_patch, varnished_patch = extract_training_region(clean_img, varnished_img)
    save_image(os.path.join(output_dir, "clean_patch.png"), clean_patch)
    save_image(os.path.join(output_dir, "varnished_patch.png"), varnished_patch)

    # -------- Make patch dataset --------
    inputs, targets = make_patches(
        clean_patch,
        varnished_patch,
        patch_size=patch_size,
        stride=stride
    )

    print("Number of training patches:", inputs.shape[0])

    dataset = PatchDataset(inputs, targets)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # -------- Build and train model --------
    model = SimpleCleaningCNN()
    model = train_model(
        model,
        dataloader,
        num_epochs=num_epochs,
        lr=learning_rate,
        device=device
    )

    # -------- Apply model to whole varnished image --------
    cleaned_full = clean_full_image(
        model,
        varnished_img,
        device=device,
        tile_size=256,
        overlap=32
    )

    save_image(os.path.join(output_dir, "cleaned_full.png"), cleaned_full)
    print("Done! Check the 'mona_outputs' folder.")

if __name__ == "__main__":
    main()

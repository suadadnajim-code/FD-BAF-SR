# Test cell: evaluate the trained model on paired LR/GT images

import os
import glob
import sys
import warnings

import cv2
import lpips
import numpy as np
import pandas as pd
import torch

# BasicSR path for PSNR/SSIM metrics/ use your path
sys.path.insert(0, "/mnt/c/Users/lenovo/BasicSR")
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim

from Module import MedSwinFusionGenerator

warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release*")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")


def load_dists(device):
    """Load DISTS metric if available."""
    try:
        from DISTS_pytorch import DISTS
        return DISTS().eval().to(device)
    except Exception:
        try:
            from dists_pytorch import DISTS
            return DISTS().eval().to(device)
        except Exception as e:
            print("DISTS could not be loaded:", e)
            return None


def to_3ch_minus1_1(img01_hw):
    """Convert a grayscale image in [0,1] with shape (H,W) to tensor (1,3,H,W) in [-1,1]."""
    t = torch.from_numpy(img01_hw).float()[None, None, ...]
    t = t.repeat(1, 3, 1, 1)
    return t * 2.0 - 1.0


def list_images(folder):
    """Return sorted image paths from a folder."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


# use your Paths
lr_dir = "/home/sudad/project/LR_test_88"
gt_dir = "/home/sudad/project/Test-352"
out_dir = "/home/sudad/project/exper-fusing-Frequency-baraches/SR-TEST-Results"
ckpt_path = "/home/sudad/project/exper-fusing-Frequency-baraches/best.pt"
csv_path = os.path.join(out_dir, "metrics_per_image.csv")

os.makedirs(out_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Load checkpoint
ckpt = torch.load(ckpt_path, map_location=device)
cfg = ckpt.get("cfg", {})

scale = int(cfg.get("scale", 4))
lr_size = int(cfg.get("lr_size", 88))
hr_size = lr_size * scale

# Load model
net = MedSwinFusionGenerator(
    scale=scale,
    out_ch=1
).to(device).eval()

net.load_state_dict(ckpt["gen"], strict=True)
print("Loaded checkpoint:", os.path.basename(ckpt_path))

# Load perceptual metrics
lpips_fn = lpips.LPIPS(net="alex").eval().to(device)
dists_fn = load_dists(device)

# Match LR and GT files by filename
lr_files = list_images(lr_dir)
gt_files = list_images(gt_dir)

lr_map = {os.path.basename(p): p for p in lr_files}
gt_map = {os.path.basename(p): p for p in gt_files}
common = sorted(set(lr_map.keys()) & set(gt_map.keys()))

print("Common pairs:", len(common))

rows = []

with torch.no_grad():
    for name in common:
        lr = cv2.imread(lr_map[name], cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(gt_map[name], cv2.IMREAD_GRAYSCALE)

        if lr is None or gt is None:
            print("Skipped unreadable image:", name)
            continue

        if lr.dtype != np.uint8:
            lr = lr.astype(np.uint8)
        if gt.dtype != np.uint8:
            gt = gt.astype(np.uint8)

        if lr.shape != (lr_size, lr_size) or gt.shape != (hr_size, hr_size):
            print(f"Skipped unexpected size: {name} | LR{lr.shape}, GT{gt.shape}")
            continue

        lr01 = lr.astype(np.float32) / 255.0
        gt01 = gt.astype(np.float32) / 255.0

        lr_t = torch.from_numpy(lr01)[None, None, ...].to(device)

        sr_t = net(lr_t).clamp(0, 1)
        sr01 = sr_t.squeeze().cpu().numpy()

        sr_u8 = (sr01 * 255.0).round().clip(0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, name), sr_u8)

        psnr = calculate_psnr(sr_u8, gt, crop_border=0, test_y_channel=False)
        ssim = calculate_ssim(sr_u8, gt, crop_border=0, test_y_channel=False)

        sr_lp = to_3ch_minus1_1(sr01).to(device)
        gt_lp = to_3ch_minus1_1(gt01).to(device)

        lpips_value = float(lpips_fn(sr_lp, gt_lp).item())

        if dists_fn is not None:
            dists_value = float(dists_fn(sr_lp, gt_lp).item())
        else:
            dists_value = np.nan

        rows.append({
            "name": name,
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_value,
            "dists": dists_value,
        })

df = pd.DataFrame(rows)

summary = pd.DataFrame([
    {
        "name": "MEAN",
        "psnr": df["psnr"].mean(),
        "ssim": df["ssim"].mean(),
        "lpips": df["lpips"].mean(),
        "dists": df["dists"].mean(),
    },
    {
        "name": "STD",
        "psnr": df["psnr"].std(ddof=1),
        "ssim": df["ssim"].std(ddof=1),
        "lpips": df["lpips"].std(ddof=1),
        "dists": df["dists"].std(ddof=1),
    },
])

out_df = pd.concat([df, summary], ignore_index=True)
out_df.to_csv(csv_path, index=False)

print("Saved SR images to:", out_dir)
print("Saved CSV to:", csv_path)

display(out_df.tail(10))

"""Measure SSIM and L1 for UNet and RDNet on the same test images.

Run:  python evaluate.py <folder_with_input_images> <folder_with_ground_truth>
Pairs are matched by file name (without extension). Writes eval_results.json,
which server.py shows in the training cards after a restart.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

import server

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def files(folder):
    return {os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in sorted(os.listdir(folder)) if f.lower().endswith(EXT)}


def load(path):
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def ssim(a, b):
    """Standard SSIM (11x11 Gaussian window, sigma 1.5), averaged over RGB. Images in 0-1."""
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean((2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    inputs, truths = files(sys.argv[1]), files(sys.argv[2])
    names = sorted(set(inputs) & set(truths))
    if not names:
        sys.exit("No matching file names between the two folders.")
    if server.ERRORS:
        sys.exit(f"Models failed to load: {server.ERRORS}")
    runners = {"unet": server.run_unet, "rdnet": server.run_rdnet}
    scores = {k: {"ssim": [], "l1": []} for k in ("input", *runners)}
    for i, n in enumerate(names, 1):
        x, y = load(inputs[n]), load(truths[n])
        if x.shape != y.shape:
            sys.exit(f"Size mismatch for '{n}': input {x.shape}, ground truth {y.shape}")
        gt = y.astype(np.float32) / 255
        for k in scores:
            with torch.no_grad():
                out = x.astype(np.float32) / 255 if k == "input" else runners[k](x)
            out = (np.clip(out, 0, 1) * 255).round().astype(np.float32) / 255  # same as the saved PNG
            scores[k]["ssim"].append(ssim(out, gt))
            scores[k]["l1"].append(float(np.abs(out - gt).mean()))
        print(f"{i}/{len(names)} {n}")
    res = {k: {m: float(np.mean(v)) for m, v in s.items()} for k, s in scores.items()}
    res["images"] = len(names)
    res["rdnet_variant"] = server.VARIANT
    with open(os.path.join(server.BASE, "eval_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nAverage over {len(names)} images")
    for k in scores:
        print(f"{k:6s} SSIM {res[k]['ssim']:.4f}   L1 {res[k]['l1']:.4f}")


if __name__ == "__main__":
    main()

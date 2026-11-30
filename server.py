
"""Backend for the Restoration Lab.   Run:  python server.py   then open http://127.0.0.1:5000

POST /predict/unet    UNet (weights/unet.pth), same pre/post-processing as your inference()
POST /predict/rdnet   RDNet = RD detector -> RR restoration (authors' weights)
GET  /info/<name>     model summary + architecture + training numbers (used by the Models tab)
GET  /health          what loaded / errors

Env: RDNET_VARIANT=ft195 (default) or base   -> which RD+RR weight pair to use
     RDNET_MAX_SIDE=1024 (default)           -> larger images are downscaled for RDNet, then resized back
     PORT=5000 (default)
"""
import io
import json
import os
import traceback

import cv2
import numpy as np
import torch
from flask import Flask, request, send_file, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps

from models import UNet, RDNet

app = Flask(__name__)
CORS(app)
device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = os.path.dirname(os.path.abspath(__file__))
UNET_DIM = 512  # input_dim used when the UNet was trained
RDNET_MAX_SIDE = int(os.environ.get("RDNET_MAX_SIDE", "1024"))  # protects against out-of-memory
PORT = int(os.environ.get("PORT", "5000"))

VARIANT = os.environ.get("RDNET_VARIANT", "ft195")
RD_PATH = "weights/rdnet_det_ft195.pth" if VARIANT == "ft195" else "weights/rdnet_det.pth"
RR_PATH = "weights/rdnet_rr_ft195.pth" if VARIANT == "ft195" else "weights/rdnet_rr.pth"
WEIGHTS = {"unet": "weights/unet.pth", "rdnet": f"{RD_PATH} + {RR_PATH}"}


def read_sd(path):
    full = os.path.join(BASE, path)
    if not os.path.isfile(full):
        raise FileNotFoundError(f"Weight file not found: {full}")
    if os.path.getsize(full) < 10_000:
        raise ValueError(f"Weight file is too small to be real (Git LFS pointer or broken download?): {full}")
    sd = torch.load(full, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):  # unwrap training checkpoints
        if isinstance(sd, dict) and isinstance(sd.get(key), dict):
            sd = sd[key]
            break
    # drop the "module." prefix added by nn.DataParallel
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


def build_unet():
    m = UNet()
    m.load_state_dict(read_sd("weights/unet.pth"), strict=True)
    return m


def build_rdnet():
    m = RDNet()
    m.det.load_state_dict(read_sd(RD_PATH), strict=True)
    m.rr.load_state_dict(read_sd(RR_PATH), strict=True)
    return m


MODELS, ERRORS = {}, {}
for _n, _b in (("unet", build_unet), ("rdnet", build_rdnet)):
    try:
        MODELS[_n] = _b().to(device).eval()
        print(f"[ok] loaded {_n} on {device}")
    except Exception as e:  # keep the server up so the other model still works
        ERRORS[_n] = f"{type(e).__name__}: {e}"
        print(f"[fail] {_n}: {ERRORS[_n]}")


def to_png(arr):
    """float HxWx3 in 0-1 -> PNG response."""
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


def run_unet(rgb):
    """Mirror of inference() in methods.py: fit into 512x512, black padding, run, crop, resize back."""
    H, W = rgb.shape[:2]
    sf = min(UNET_DIM / H, UNET_DIM / W)
    sh, sw = round(sf * H), round(sf * W)
    img = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA if sf < 1 else cv2.INTER_LINEAR)
    top, left = (UNET_DIM - sh) // 2, (UNET_DIM - sw) // 2
    img = cv2.copyMakeBorder(img, top, UNET_DIM - sh - top, left, UNET_DIM - sw - left,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    out = MODELS["unet"](x)[0].cpu().permute(1, 2, 0).numpy()  # model already ends in sigmoid
    out = out[top:top + sh, left:left + sw]
    # your script stops at the scaled size; the UI compares with the original, so resize back to it
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA if sf > 1 else cv2.INTER_LINEAR)


def run_rdnet(rgb):
    H, W = rgb.shape[:2]
    sf = min(1.0, RDNET_MAX_SIDE / max(H, W))
    if sf < 1:
        img = cv2.resize(rgb, (max(1, round(sf * W)), max(1, round(sf * H))), interpolation=cv2.INTER_AREA)
    else:
        img = rgb.copy()
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    out = MODELS["rdnet"](x)[0].cpu().permute(1, 2, 0).numpy()
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR) if sf < 1 else out


ARCH = {
    "unet": [
        ("Input", "RGB image, fitted into 512 x 512 with black padding", "io"),
        ("Encoder 1", "2 x Conv3x3 + ReLU, 32 ch, 512 x 512", "enc"),
        ("Encoder 2", "MaxPool, 3 x Conv3x3 + ReLU, 64 ch, 256 x 256", "enc"),
        ("Encoder 3", "MaxPool, 4 x Conv3x3 + ReLU, 256 ch, 128 x 128", "enc"),
        ("Bottleneck", "MaxPool, 3 x Conv3x3 + ReLU, 512 ch, 64 x 64, then ConvTranspose 2x2", "mid"),
        ("Decoder 3", "Concat skip (Enc 3), 4 x Conv3x3, ConvTranspose to 64 ch", "dec"),
        ("Decoder 2", "Concat skip (Enc 2), 3 x Conv3x3, ConvTranspose to 32 ch", "dec"),
        ("Decoder 1", "Concat skip (Enc 1), 2 x Conv3x3, 32 ch", "dec"),
        ("Output", "Conv3x3 to 3 ch, then sigmoid", "io"),
    ],
    "rdnet": [
        ("Input", "RGB image, any size", "io"),
        ("RD detector (10.8M)", "ImageNet normalise, EfficientNet-B3 backbone (head removed)", "enc"),
        ("Multi-scale features", "Every 2nd block (13 levels), each squeezed to 16 ch, resized and concatenated (208 ch)", "enc"),
        ("Fusion + refine", "1x1 convs to 32 ch, 6 residual blocks, 1x1 conv to a 1-ch reflection map", "enc"),
        ("RR stem (17.2M)", "Image: Conv3x3 to 32 ch. Reflection map: Conv3x3 + 3 NAF blocks. Concat, merge to 32 ch", "enc"),
        ("RR encoder x4", "NAF blocks 1/1/1/28 at 32/64/128/256 ch, stride-2 downsampling", "enc"),
        ("RR middle", "1 NAF block, 512 ch", "mid"),
        ("RR decoder x4", "PixelShuffle upsample, skip add, 1 NAF block per level", "dec"),
        ("Output", "Conv3x3 to 3 ch = clean image (no input residual)", "io"),
    ],
}
TRAINING = {
    "unet": {
        "note": "Trained by us from scratch on OpenRR-1k (800 training images), 20 epochs.",
        "stats": [["Best val SSIM", "0.9386 (ep 19)"], ["Val SSIM ep 1 / ep 20", "0.7714 / 0.9366"],
                  ["L1 loss ep 1 / ep 20", "0.0936 / 0.0394"], ["Test SSIM", "0.9334"], ["Test L1", "0.0424"]],
    },
    "rdnet": {
        "note": "Authors' pretrained weights, no training by us (ImageNet-type backbone, fine-tuned on OpenRR-1k by the authors).",
        "stats": [["Training by us", "None (pretrained)"], ["Detector backbone", "EfficientNet-B3"],
                  ["Restoration net", "NAFNet-style"], ["Detector / restoration size", "10.8M / 17.2M"],
                  ["Total parameters", "28.0M"]],
    },
}


def training_info(name):
    """Fixed notes plus the numbers measured by evaluate.py, if it has been run."""
    info = {"note": TRAINING[name]["note"], "stats": list(TRAINING[name]["stats"])}
    path = os.path.join(BASE, "eval_results.json")
    if os.path.isfile(path):
        with open(path) as f:
            r = json.load(f)
        if name != "rdnet" or r["rdnet_variant"] == VARIANT:
            n = r["images"]
            info["stats"] += [[f"Measured SSIM ({n} images)", f"{r[name]['ssim']:.4f}"],
                              [f"Measured L1 ({n} images)", f"{r[name]['l1']:.4f}"],
                              ["SSIM of unprocessed input", f"{r['input']['ssim']:.4f}"]]
    return info


@app.get("/")
def index():
    return send_from_directory(BASE, "index.html")


@app.get("/info/<name>")
def info(name):
    if name not in MODELS:
        return {"error": ERRORS.get(name, "unknown model")}, 404
    m = MODELS[name]
    params = sum(p.numel() for p in m.parameters())
    convs = sum(isinstance(x, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)) for x in m.modules())
    return {
        "name": name, "params": params, "conv_layers": convs, "device": device,
        "weights": WEIGHTS[name], "size_mb": round(params * 4 / 1e6, 1),
        "input": "RGB image, values 0-1", "output": "RGB image, same size, values 0-1",
        "arch": [{"name": a, "detail": b, "kind": c} for a, b, c in ARCH[name]],
        "training": training_info(name),
    }


@app.get("/health")
def health():
    return {"loaded": list(MODELS), "errors": ERRORS, "device": device, "rdnet_variant": VARIANT}


@app.post("/predict/<name>")
def predict(name):
    if name not in MODELS:
        return {"error": f"Model '{name}' is not loaded: {ERRORS.get(name, 'unknown name')}"}, 404
    if "image" not in request.files:
        return {"error": "No file was sent in the 'image' field"}, 400
    try:
        img = ImageOps.exif_transpose(Image.open(request.files["image"].stream))  # match browser rotation
        rgb = np.array(img.convert("RGB"))
        with torch.no_grad():
            out = run_unet(rgb) if name == "unet" else run_rdnet(rgb)
        return to_png(out)
    except Exception as e:  # send the real reason to the page and print the full trace here
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}"}, 500


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT)

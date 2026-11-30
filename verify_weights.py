"""Checks that every layer name + shape in each checkpoint matches models.py.  Run: python verify_weights.py"""
import torch
from models import UNet, RDNetDet, RDNetRR


def check(name, model, path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    ok = not (missing or unexpected)
    print(f"{name:18s} {'OK' if ok else 'MISMATCH'}  missing={len(missing)} unexpected={len(unexpected)}")


check("UNet", UNet(), "weights/unet.pth")
check("RD detector", RDNetDet(), "weights/rdnet_det.pth")
check("RD detector ft195", RDNetDet(), "weights/rdnet_det_ft195.pth")
check("RR restoration", RDNetRR(), "weights/rdnet_rr.pth")
check("RR restoration ft195", RDNetRR(), "weights/rdnet_rr_ft195.pth")

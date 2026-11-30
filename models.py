"""Architectures reconstructed from the layer names/shapes in the checkpoints.

UNet      -> weights/unet.pth                 (50 tensors)
RDNetRR   -> weights/rdnet_rr_ft195.pth       (722 tensors, NAFNet-style restoration net)
RDNetDet  -> weights/rdnet_det_ft195.pth      (774 tensors, EfficientNet-B3 reflection detector)
RDNet     -> RDNetDet + RDNetRR in one module (28.0M parameters)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- UNet ----
def _convs(chans, pool=False, up=None):
    layers = [nn.MaxPool2d(2)] if pool else []
    for i, o in chans:
        layers += [nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True)]
    if up:
        layers += [nn.ConvTranspose2d(up[0], up[1], 2, stride=2), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.eblock_1 = _convs([(3, 32), (32, 32)])
        self.eblock_2 = _convs([(32, 64), (64, 64), (64, 64)], pool=True)
        self.eblock_3 = _convs([(64, 256), (256, 256), (256, 256), (256, 256)], pool=True)
        self.bottle_neck = _convs([(256, 512), (512, 512), (512, 512)], pool=True, up=(512, 256))
        self.dblock_3 = _convs([(512, 256), (256, 256), (256, 256), (256, 256)], up=(256, 64))
        self.dblock_2 = _convs([(128, 64), (64, 64), (64, 64)], up=(64, 32))
        self.dblock_1 = _convs([(64, 32), (32, 32)])
        self.final_block = nn.Conv2d(32, 3, 3, padding=1)
        self.normalizing_sig = nn.Sigmoid()

    def forward(self, x):
        e1 = self.eblock_1(x)
        e2 = self.eblock_2(e1)
        e3 = self.eblock_3(e2)
        b = self.bottle_neck(e3)
        d3 = self.dblock_3(torch.cat([b, e3], 1))
        d2 = self.dblock_2(torch.cat([d3, e2], 1))
        d1 = self.dblock_1(torch.cat([d2, e1], 1))
        return self.normalizing_sig(self.final_block(d1))


# ------------------------------------------------------ NAFNet-style RR ----
class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c * 2
        self.conv1 = nn.Conv2d(c, d, 1)
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.sg = SimpleGate()
        self.conv4 = nn.Conv2d(c, d, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.conv2(self.conv1(self.norm1(inp)))
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class RDNetRR(nn.Module):
    """Restoration net. Takes the RGB image AND a 1-channel detection map."""

    def __init__(self, width=32, enc=(1, 1, 1, 28), mid=1, dec=(1, 1, 1, 1), det_blocks=3):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.intro_Det = nn.Conv2d(1, width, 3, padding=1)
        self.DetEnc = nn.Sequential(*[NAFBlock(width) for _ in range(det_blocks)])
        self.Merge_conv = nn.Conv2d(width * 2, width, 3, padding=1)
        self.encoders, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.ups, self.downs = nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c) for _ in range(mid)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        self.pad = 2 ** len(enc)

    def forward(self, inp, det):
        _, _, h, w = inp.shape
        ph, pw = (-h) % self.pad, (-w) % self.pad
        inp_p = F.pad(inp, (0, pw, 0, ph))
        det_p = F.pad(det, (0, pw, 0, ph))
        x = self.intro(inp_p)
        d = self.DetEnc(self.intro_Det(det_p))
        x = self.Merge_conv(torch.cat([x, d], 1))
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for dec, up, s in zip(self.decoders, self.ups, reversed(skips)):
            x = dec(up(x) + s)
        x = self.ending(x)  # predicts the clean image directly (no input residual)
        return x[:, :, :h, :w]


# ------------------------------------------- RD: EfficientNet-B3 detector ----
def swish(x):
    return x * torch.sigmoid(x)


class SameConv(nn.Conv2d):
    """efficientnet_pytorch's Conv2dStaticSamePadding: padding is FIXED at build time from an assumed
    image size (300 for B3), exactly like the authors' model. Same state_dict keys as nn.Conv2d."""

    def __init__(self, i, o, k, stride=1, groups=1, bias=True, image_size=1):
        super().__init__(i, o, k, stride=stride, groups=groups, bias=bias)
        oh = -(-image_size // stride)
        p = max((oh - 1) * stride + k - image_size, 0)
        self._pad = (p // 2, p - p // 2, p // 2, p - p // 2)

    def forward(self, x):
        if any(self._pad):
            x = F.pad(x, self._pad)
        return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def _bn(c):
    return nn.BatchNorm2d(c, eps=1e-3)


class MBConv(nn.Module):
    def __init__(self, i, o, k, stride, e, image_size):
        super().__init__()
        mid = i * e
        self.has_expand = e != 1
        if self.has_expand:
            self._expand_conv = SameConv(i, mid, 1, bias=False)
            self._bn0 = _bn(mid)
        self._depthwise_conv = SameConv(mid, mid, k, stride=stride, groups=mid, bias=False, image_size=image_size)
        self._bn1 = _bn(mid)
        sq = max(1, int(i * 0.25))
        self._se_reduce = SameConv(mid, sq, 1)
        self._se_expand = SameConv(sq, mid, 1)
        self._project_conv = SameConv(mid, o, 1, bias=False)
        self._bn2 = _bn(o)
        self.skip = stride == 1 and i == o

    def forward(self, x):
        h = x
        if self.has_expand:
            h = swish(self._bn0(self._expand_conv(h)))
        h = swish(self._bn1(self._depthwise_conv(h)))
        w = self._se_expand(swish(self._se_reduce(F.adaptive_avg_pool2d(h, 1))))
        h = torch.sigmoid(w) * h
        h = self._bn2(self._project_conv(h))
        return x + h if self.skip else h


class EffNetB3(nn.Module):
    # (repeats, kernel, stride, expand, in, out) for EfficientNet-B3
    STAGES = [(2, 3, 1, 1, 40, 24), (3, 3, 2, 6, 24, 32), (3, 5, 2, 6, 32, 48), (5, 3, 2, 6, 48, 96),
              (5, 5, 1, 6, 96, 136), (6, 5, 2, 6, 136, 232), (2, 3, 1, 6, 232, 384)]

    def __init__(self):
        super().__init__()
        size = 300  # EfficientNet-B3 default image_size (drives the static padding)
        self._conv_stem = SameConv(3, 40, 3, stride=2, bias=False, image_size=size)
        self._bn0 = _bn(40)
        size = -(-size // 2)
        self._blocks = nn.ModuleList()
        for r, k, s, e, i, o in self.STAGES:
            for n in range(r):
                self._blocks.append(MBConv(i if n == 0 else o, o, k, s if n == 0 else 1, e, size))
                if n == 0:
                    size = -(-size // s)
        self._conv_head = SameConv(384, 1536, 1, bias=False)  # unused (head removed) but kept for the weights
        self._bn1 = _bn(1536)

    def features(self, x):
        x = swish(self._bn0(self._conv_stem(x)))
        feats = []
        for i, b in enumerate(self._blocks):
            x = b(x)
            if i % 2 == 0:  # every 2nd block -> 13 levels
                feats.append(x)
        return feats


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-5)


def _cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class _Res(nn.Module):
    def __init__(self, c=32, e=4):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c * e, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c * e)
        self.conv2 = nn.Conv2d(c * e, c * e, 3, padding=1, groups=c * e, bias=False)
        self.bn2 = nn.BatchNorm2d(c * e)
        self.conv3 = nn.Conv2d(c * e, c, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        return x + self.bn3(self.conv3(h))


class RDNetDet(nn.Module):
    """Reflection detector: image (0-1) -> 1-channel reflection map (0-1)."""

    CH = [24, 32, 32, 48, 96, 96, 96, 136, 136, 232, 232, 232, 384]

    def __init__(self):
        super().__init__()
        self.feat_net = EffNetB3()
        self.norm = _Norm()
        self.proj_convs = nn.ModuleList([_cbr(c, 16) for c in self.CH])
        self.temp_conv = _cbr(208, 208)
        self.stem_conv = _cbr(208, 32)
        self.convs = nn.ModuleList([_Res() for _ in range(6)])
        self.pred_conv = nn.Sequential(nn.Conv2d(32, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = self.feat_net.features(self.norm(x))
        size = feats[0].shape[-2:]
        ps = [F.interpolate(p(f), size=size, mode="bilinear", align_corners=False)
              for p, f in zip(self.proj_convs, feats)]
        y = self.stem_conv(self.temp_conv(torch.cat(ps, 1)))
        for b in self.convs:
            y = b(y)
        y = F.interpolate(self.pred_conv(y), size=(h, w), mode="bilinear", align_corners=False)
        return y  # raw map, no sigmoid (as in the authors' RefDet.forward)


class RDNet(nn.Module):
    """Full pipeline: detector -> restoration. Input/output: (1,3,H,W) in 0-1."""

    def __init__(self):
        super().__init__()
        self.det = RDNetDet()
        self.rr = RDNetRR()

    def forward(self, x):
        d = self.det(x)
        print(f"[rdnet] detection map range {d.min().item():.3f} .. {d.max().item():.3f}")
        return self.rr(x, d).clamp(0, 1)

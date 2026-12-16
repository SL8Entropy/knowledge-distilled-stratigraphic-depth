"""U-Net over the (blocks x candidate depths) grid with a pretrained timm encoder.

The same network serves as the ConvNeXt-Small teacher and the FastViT-SA12 student; only
the encoder differs. Output: one logit per block and candidate depth. A softmax over the
400 depths followed by an expectation gives the normalised TVT offset of each block.
"""
import timm
import torch
import torch.nn.functional as F
from torch import nn

from . import config as C


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Two 3x3 conv + BN layers with SiLU and a (projected) residual."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        return F.silu(self.bn2(self.conv2(self.conv1(x))) + self.skip(x))


class UpBlock(nn.Module):
    """Bilinear upsample to the skip size, concatenate, project, residual block."""

    def __init__(self, in_ch, skip_ch):
        super().__init__()
        self.proj = nn.Conv2d(in_ch + skip_ch, skip_ch, 1, bias=False)
        self.block = ResBlock(skip_ch, skip_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(self.proj(torch.cat([x, skip], 1)))


class FullResBlock(nn.Module):
    """Upsample the decoder output to full resolution, add the stem skip, residual block."""

    def __init__(self, ch):
        super().__init__()
        self.block = ResBlock(ch, ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(x + skip)


class BatchNorm2dFp32(nn.Module):
    """BatchNorm that always runs in fp32 (replaces ConvNeXt's LayerNorm2d)."""

    def __init__(self, num_features, eps):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=C.ENCODER_BN_MOMENTUM)

    def forward(self, x):
        if x.dtype in (torch.float16, torch.bfloat16):
            return self.bn(x.float()).to(x.dtype)
        return self.bn(x)


class ChannelLastBatchNorm2d(BatchNorm2dFp32):
    """Same, for ConvNeXt's channels-last LayerNorm inside each block."""

    def forward(self, x):
        return super().forward(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def layernorm_to_batchnorm(module):
    """Swap every ConvNeXt LayerNorm for BatchNorm, keeping the pretrained affine weights."""
    for name, child in list(module.named_children()):
        kind = type(child).__name__
        if kind in ("LayerNorm2d", "LayerNorm"):
            cls = BatchNorm2dFp32 if kind == "LayerNorm2d" else ChannelLastBatchNorm2d
            new = cls(child.normalized_shape[0], eps=max(child.eps, C.ENCODER_BN_EPS))
            with torch.no_grad():
                new.bn.weight.copy_(child.weight)
                new.bn.bias.copy_(child.bias)
            setattr(module, name, new)
        else:
            layernorm_to_batchnorm(child)


class UNetEncoderDecoder(nn.Module):
    def __init__(self, encoder_name, in_ch=C.NUM_CHANNELS, emb=C.EMB_DIM, pretrained=True):
        super().__init__()
        backbone = timm.create_model(encoder_name, pretrained=pretrained, num_classes=0)
        stages = list(backbone.stages)
        widths = [int(info["num_chs"]) for info in backbone.feature_info]
        if len(widths) == len(stages) + 1:  # FastViT also lists its stem
            widths = widths[1:]
        for stage in stages:  # no-op for FastViT, which has no LayerNorm in its stages
            layernorm_to_batchnorm(stage)
        self.stem = ResBlock(in_ch, emb)                           # full resolution skip
        self.stem_down = nn.AvgPool2d(C.STEM_STRIDE, C.STEM_STRIDE, ceil_mode=True)
        self.to_backbone = nn.Conv2d(emb, widths[0], 1)
        self.backbone_stages = nn.ModuleList(stages)               # patch-embedding stem omitted
        self.up_blocks = nn.ModuleList(
            UpBlock(i, s) for i, s in zip(reversed(widths[1:]), reversed(widths[:-1])))
        self.to_full_resolution = nn.Conv2d(widths[0], emb, 1, bias=False)
        self.full_up_block = FullResBlock(emb)
        self.out = ResBlock(emb, emb)

    def forward(self, x):
        stem_skip = self.stem(x)
        x = self.to_backbone(self.stem_down(stem_skip))
        skips = []
        for i, stage in enumerate(self.backbone_stages):
            x = stage(x)
            if i < len(self.backbone_stages) - 1:
                skips.append(x)
        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)
        x = self.full_up_block(self.to_full_resolution(x), stem_skip)
        return self.out(x)


class DepthNet(nn.Module):
    """Scores 400 candidate depths per block; returns (prediction, alignment logits)."""

    def __init__(self, encoder_name, pretrained=True):
        super().__init__()
        self.unet = UNetEncoderDecoder(encoder_name, pretrained=pretrained)
        self.alignment_head = nn.Conv2d(C.EMB_DIM, 1, 1)
        axis = torch.linspace(-C.TW_WINDOW + C.TW_WINDOW / C.TW_LEN,
                              C.TW_WINDOW - C.TW_WINDOW / C.TW_LEN, C.TW_LEN)
        self.register_buffer("depth_axis", (axis - C.TARGET_MEAN) / C.TARGET_STD, persistent=False)

    def forward(self, x):
        logits = self.alignment_head(self.unet(x)).squeeze(1)       # (B, blocks, depths)
        prob = logits.softmax(-1)
        pred = (prob * self.depth_axis.to(prob.dtype)).sum(-1)      # soft-argmax read-out
        return pred, logits


def reparameterize(model):
    """Merge FastViT's training-time branches into single convs (ConvNeXt: no-op)."""
    from timm.utils.model import reparameterize_model
    model.eval()
    return reparameterize_model(model, inplace=True)

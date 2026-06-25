"""
transfer_encoder.py  —  Phase 4c
ResNet34-based Attention U-Net. ResNet34 IS the encoder.

Verified encoder shapes for 512x512 input:
  s   = stem output  : [B, 64,  256, 256]
  e1  = layer1 output: [B, 64,  128, 128]
  e2  = layer2 output: [B, 128,  64,  64]
  e3  = layer3 output: [B, 256,  32,  32]
  e4  = layer4 output: [B, 512,  16,  16]  <- bottleneck input
  b   = bottleneck   : [B, 512,  16,  16]  (no extra spatial reduce)

Decoder (4 upsampling steps back to 256x256, then x2 interpolate to 512):
  up4(b)  = [B, 512,  32,  32]  <- cat with e3 [B, 256]  -> dec4 -> d4 [B, 256]
  up3(d4) = [B, 256,  64,  64]  <- cat with e2 [B, 128]  -> dec3 -> d3 [B, 128]
  up2(d3) = [B, 128, 128, 128]  <- cat with e1 [B,  64]  -> dec2 -> d2 [B,  64]
  up1(d2) = [B,  64, 256, 256]  <- cat with s  [B,  64]  -> dec1 -> d1 [B,  64]
  final(d1) -> [B, num_classes, 256, 256]
  interpolate x2 -> [B, num_classes, 512, 512]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pathlib import Path


# ── Sub-modules ─────────────────────────────────────────────────────────────

class SpectralChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super().__init__()
        mid = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False), nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.shape
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)


class AttentionGate(nn.Module):
    """
    g  = gating signal  (from decoder, may differ in spatial size)
    x  = skip connection (from encoder)
    """
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x = nn.Sequential(nn.Conv2d(f_l, f_int, 1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        g_p = self.W_g(g)
        x_p = self.W_x(x)
        if g_p.shape[2:] != x_p.shape[2:]:
            g_p = F.interpolate(g_p, size=x_p.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(F.relu(g_p + x_p, inplace=True))


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.block(x)


# ── Main model ───────────────────────────────────────────────────────────────

class ResNetAttentionUNet(nn.Module):
    def __init__(self, in_channels=6, num_classes=2, pretrained_path=None, num_pretrain_classes=4):
        super().__init__()
        self.spectral_attn = SpectralChannelAttention(in_channels)

        # ── ResNet34 backbone ──────────────────────────────────────────
        resnet = models.resnet34(weights=None)
        if pretrained_path and Path(pretrained_path).exists():
            resnet.fc = nn.Linear(512, num_pretrain_classes)
            state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            resnet.load_state_dict(state)
            print(f"Loaded pretrained encoder from {pretrained_path}")
        else:
            print("No pretrained weights found — using random init")

        # ── Adapt conv1: 3 -> in_channels ─────────────────────────────
        old = resnet.conv1
        new = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new.weight[:, :3] = old.weight
            if in_channels > 3:
                new.weight[:, 3:] = old.weight.mean(1, keepdim=True).expand(-1, in_channels-3, -1, -1)
        resnet.conv1 = new
        print(f"  conv1 adapted: 3 -> {in_channels} channels")

        # ── Encoder ────────────────────────────────────────────────────
        self.enc_stem   = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # -> [B,  64, H/2, W/2]
        self.enc_pool   = resnet.maxpool                                          # -> [B,  64, H/4, W/4]
        self.enc_layer1 = resnet.layer1    # -> [B,  64, H/4,  W/4]
        self.enc_layer2 = resnet.layer2    # -> [B, 128, H/8,  W/8]
        self.enc_layer3 = resnet.layer3    # -> [B, 256, H/16, W/16]
        self.enc_layer4 = resnet.layer4    # -> [B, 512, H/32, W/32]

        # ── Bottleneck (no extra spatial pooling) ──────────────────────
        # e4 = [B, 512, H/32, W/32]; we refine without downsampling
        self.bottleneck = ConvBlock(512, 512)   # keeps same spatial size

        # ── Decoder ────────────────────────────────────────────────────
        # up4(b)  [B, 256, H/16] + attn4(e3) [B, 256, H/16] -> dec4 -> [B, 256, H/16]
        self.up4   = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.attn4 = AttentionGate(f_g=256, f_l=256, f_int=128)
        self.dec4  = ConvBlock(512, 256)    # 256+256 = 512 in

        # up3(d4) [B, 128, H/8]  + attn3(e2) [B, 128, H/8]  -> dec3 -> [B, 128, H/8]
        self.up3   = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.attn3 = AttentionGate(f_g=128, f_l=128, f_int=64)
        self.dec3  = ConvBlock(256, 128)    # 128+128 = 256 in

        # up2(d3) [B, 64, H/4]   + attn2(e1) [B,  64, H/4]  -> dec2 -> [B, 64, H/4]
        self.up2   = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.attn2 = AttentionGate(f_g=64, f_l=64, f_int=32)
        self.dec2  = ConvBlock(128, 64)     # 64+64 = 128 in

        # up1(d2) [B, 64, H/2]   + attn1(s)  [B,  64, H/2]  -> dec1 -> [B, 64, H/2]
        self.up1   = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.attn1 = AttentionGate(f_g=64, f_l=64, f_int=32)
        self.dec1  = ConvBlock(128, 64)     # 64+64 = 128 in

        # Final: interpolate x2 from H/2 -> H
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        x  = self.spectral_attn(x)

        # Encode
        s  = self.enc_stem(x)
        e1 = self.enc_layer1(self.enc_pool(s))
        e2 = self.enc_layer2(e1)
        e3 = self.enc_layer3(e2)
        e4 = self.enc_layer4(e3)
        b  = self.bottleneck(e4)

        # Decode — each up pairs with one encoder level back
        up4 = self.up4(b)
        d4  = self.dec4(torch.cat([up4, self.attn4(up4, e3)], dim=1))

        up3 = self.up3(d4)
        d3  = self.dec3(torch.cat([up3, self.attn3(up3, e2)], dim=1))

        up2 = self.up2(d3)
        d2  = self.dec2(torch.cat([up2, self.attn2(up2, e1)], dim=1))

        up1 = self.up1(d2)
        d1  = self.dec1(torch.cat([up1, self.attn1(up1, s)], dim=1))

        return F.interpolate(self.final(d1), scale_factor=2,
                             mode='bilinear', align_corners=False)


# ── API ──────────────────────────────────────────────────────────────────────

def build_pretrained_unet(pretrained_path, in_channels=6, num_classes=2, num_classifier_classes=4):
    return ResNetAttentionUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        pretrained_path=pretrained_path,
        num_pretrain_classes=num_classifier_classes
    )

def freeze_encoder(model):
    frozen = 0
    encoder_mods = ["spectral_attn", "enc_stem", "enc_pool",
                    "enc_layer1", "enc_layer2", "enc_layer3", "enc_layer4"]
    for name, param in model.named_parameters():
        if any(name.startswith(m) for m in encoder_mods):
            param.requires_grad = False
            frozen += 1
    print(f"Frozen {frozen} encoder parameter tensors")

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"All params unfrozen. Trainable: {trainable/1e6:.2f}M")


if __name__ == "__main__":
    model = build_pretrained_unet("pretrained_encoder.pth")
    freeze_encoder(model)
    x = torch.randn(1, 6, 512, 512)
    out = model(x)
    print(f"Output: {out.shape}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total: {total/1e6:.2f}M  Trainable: {trainable/1e6:.2f}M")

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=2):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.avg_pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w

class AttentionGate(nn.Module):
    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, 1, bias=False),
            nn.BatchNorm2d(f_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, 1, bias=False),
            nn.BatchNorm2d(f_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, g, x):
        # g comes from decoder (smaller spatial size), x from encoder skip
        # Interpolate g up to match x before adding
        g_proj = self.W_g(g)
        x_proj = self.W_x(x)
        if g_proj.shape[2:] != x_proj.shape[2:]:
            g_proj = F.interpolate(g_proj, size=x_proj.shape[2:],
                                   mode='bilinear', align_corners=False)
        return x * self.psi(F.relu(g_proj + x_proj, inplace=True))


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=6, num_classes=2, filters=[64, 128, 256, 512]):
        super().__init__()
        self.spectral_attn = SpectralChannelAttention(in_channels)
        self.enc1 = ConvBlock(in_channels, filters[0])
        self.enc2 = ConvBlock(filters[0],  filters[1])
        self.enc3 = ConvBlock(filters[1],  filters[2])
        self.enc4 = ConvBlock(filters[2],  filters[3])
        self.pool = nn.MaxPool2d(2, 2)
        self.bottleneck = ConvBlock(filters[3], filters[3] * 2)
        self.attn4 = AttentionGate(filters[3]*2, filters[3], filters[3]//2)
        self.attn3 = AttentionGate(filters[3],   filters[2], filters[2]//2)
        self.attn2 = AttentionGate(filters[2],   filters[1], filters[1]//2)
        self.attn1 = AttentionGate(filters[1],   filters[0], filters[0]//2)
        self.up4   = nn.ConvTranspose2d(filters[3]*2, filters[3], 2, stride=2)
        self.dec4  = ConvBlock(filters[3]*2, filters[3])
        self.up3   = nn.ConvTranspose2d(filters[3], filters[2], 2, stride=2)
        self.dec3  = ConvBlock(filters[2]*2, filters[2])
        self.up2   = nn.ConvTranspose2d(filters[2], filters[1], 2, stride=2)
        self.dec2  = ConvBlock(filters[1]*2, filters[1])
        self.up1   = nn.ConvTranspose2d(filters[1], filters[0], 2, stride=2)
        self.dec1  = ConvBlock(filters[0]*2, filters[0])
        self.final = nn.Conv2d(filters[0], num_classes, 1)

    def forward(self, x):
        x  = self.spectral_attn(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  self.attn4(b,  e4)], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), self.attn3(d4, e3)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), self.attn2(d3, e2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self.attn1(d2, e1)], dim=1))
        return self.final(d1)

if __name__ == "__main__":
    model  = AttentionUNet(in_channels=6, num_classes=2)
    dummy  = torch.randn(1, 6, 256, 256)
    output = model(dummy)
    print(f"Output shape: {output.shape}")

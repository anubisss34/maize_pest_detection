import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNetPlusPlus(nn.Module):
    """
    U-Net++ for multispectral pest segmentation.
    in_channels = 5  (NIR, IR, R, G, B)
    num_classes  = 2  (healthy=0, pest=1)
    """
    def __init__(self, in_channels=5, num_classes=2, filters=[64, 128, 256, 512]):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)

        # ── Encoder ───────────────────────────────────────────────
        self.enc0_0 = ConvBlock(in_channels, filters[0])
        self.enc1_0 = ConvBlock(filters[0],  filters[1])
        self.enc2_0 = ConvBlock(filters[1],  filters[2])
        self.enc3_0 = ConvBlock(filters[2],  filters[3])

        # ── Dense nested nodes ────────────────────────────────────
        self.enc0_1 = ConvBlock(filters[0] + filters[1],          filters[0])
        self.enc1_1 = ConvBlock(filters[1] + filters[2],          filters[1])
        self.enc0_2 = ConvBlock(filters[0] * 2 + filters[1],      filters[0])
        self.enc2_1 = ConvBlock(filters[2] + filters[3],          filters[2])
        self.enc1_2 = ConvBlock(filters[1] * 2 + filters[2],      filters[1])
        self.enc0_3 = ConvBlock(filters[0] * 3 + filters[1],      filters[0])

        # ── Upsamplers ────────────────────────────────────────────
        self.up1_0 = nn.ConvTranspose2d(filters[1], filters[1], 2, stride=2)
        self.up2_0 = nn.ConvTranspose2d(filters[2], filters[2], 2, stride=2)
        self.up3_0 = nn.ConvTranspose2d(filters[3], filters[3], 2, stride=2)
        self.up0_1 = nn.ConvTranspose2d(filters[1], filters[1], 2, stride=2)
        self.up1_1 = nn.ConvTranspose2d(filters[2], filters[2], 2, stride=2)
        self.up2_1 = nn.ConvTranspose2d(filters[3], filters[3], 2, stride=2)
        self.up0_2 = nn.ConvTranspose2d(filters[1], filters[1], 2, stride=2)
        self.up1_2 = nn.ConvTranspose2d(filters[2], filters[2], 2, stride=2)
        self.up0_3 = nn.ConvTranspose2d(filters[1], filters[1], 2, stride=2)

        # ── Output ────────────────────────────────────────────────
        self.final = nn.Conv2d(filters[0], num_classes, 1)

    def forward(self, x):
        # Encoder path
        x0_0 = self.enc0_0(x)
        x1_0 = self.enc1_0(self.pool(x0_0))
        x2_0 = self.enc2_0(self.pool(x1_0))
        x3_0 = self.enc3_0(self.pool(x2_0))

        # Dense skip connections
        x0_1 = self.enc0_1(torch.cat([x0_0, self.up1_0(x1_0)], dim=1))

        x1_1 = self.enc1_1(torch.cat([x1_0, self.up2_0(x2_0)], dim=1))
        x0_2 = self.enc0_2(torch.cat([x0_0, x0_1, self.up0_1(x1_1)], dim=1))

        x2_1 = self.enc2_1(torch.cat([x2_0, self.up3_0(x3_0)], dim=1))
        x1_2 = self.enc1_2(torch.cat([x1_0, x1_1, self.up1_1(x2_1)], dim=1))
        x0_3 = self.enc0_3(torch.cat([x0_0, x0_1, x0_2, self.up0_2(x1_2)], dim=1))

        return self.final(x0_3)

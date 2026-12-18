# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import math


class ECABlock(nn.Module):
    """Efficient Channel Attention — 不降维的轻量通道注意力"""
    def __init__(self, channel, b=1, gamma=2):
        super().__init__()
        t = int(abs((math.log(channel, 2) + b) / gamma))
        k_size = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=padding, stride=stride, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DWConvBlock(nn.Module):
    """带 ECA 的基础残差块"""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(8, dim), num_channels=dim)
        self.conv1 = DepthwiseSeparableConv(dim, dim)
        self.act = nn.GELU()
        self.conv2 = DepthwiseSeparableConv(dim, dim)
        self.eca = ECABlock(dim)

    def forward(self, x):
        identity = x
        x = self.norm(x)
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.eca(x)
        return x + identity


class LightweightLLIE(nn.Module):
    def __init__(self, in_channels=9, f1=32, num_blocks=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, f1, kernel_size=3, padding=1), nn.GELU())

        self.enc1 = nn.Sequential(*[DWConvBlock(f1) for _ in range(num_blocks)])
        self.down1 = nn.Conv2d(f1, f1 * 2, kernel_size=3, stride=2, padding=1)

        self.enc2 = nn.Sequential(*[DWConvBlock(f1 * 2) for _ in range(num_blocks)])
        self.down2 = nn.Conv2d(f1 * 2, f1 * 4, kernel_size=3, stride=2, padding=1)

        # 3×3 bottleneck
        self.bottleneck = nn.Sequential(*[DWConvBlock(f1 * 4) for _ in range(num_blocks)])

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(f1 * 4, f1 * 2, kernel_size=3, padding=1))
        self.fuse2 = nn.Conv2d(f1 * 4, f1 * 2, kernel_size=1)
        self.dec2 = nn.Sequential(*[DWConvBlock(f1 * 2) for _ in range(num_blocks)])

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(f1 * 2, f1, kernel_size=3, padding=1))
        self.fuse1 = nn.Conv2d(f1 * 2, f1, kernel_size=1)
        self.dec1 = nn.Sequential(*[DWConvBlock(f1) for _ in range(num_blocks)])

        self.head = nn.Conv2d(f1, 3, kernel_size=3, padding=1)

    def forward(self, x_9ch):
        cpga_prior = x_9ch[:, 0:3, :, :]
        x = self.stem(x_9ch)

        e1 = self.enc1(x)
        x = self.down1(e1)
        e2 = self.enc2(x)
        x = self.down2(e2)

        x = self.bottleneck(x)

        x = self.up2(x)
        x = torch.cat([x, e2], dim=1)
        x = self.fuse2(x)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, e1], dim=1)
        x = self.fuse1(x)
        x = self.dec1(x)

        out = self.head(x)
        return out + cpga_prior

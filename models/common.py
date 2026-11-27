"""Small conditional image networks built only from PyTorch primitives."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, latent=32, width=16):
        super().__init__()
        self.base = size // 4
        self.embed = nn.Embedding(classes, latent)
        self.fc = nn.Linear(2 * latent, 4 * width * self.base**2)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(4 * width, 2 * width, 4, 2, 1),
            nn.GroupNorm(4, 2 * width),
            nn.SiLU(),
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1),
            nn.Tanh(),
        )
        self.width = width

    def forward(self, z, y):
        h = self.fc(torch.cat((z, self.embed(y)), 1))
        return self.net(h.view(-1, 4 * self.width, self.base, self.base))


class Encoder(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, latent=32, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.embed = nn.Embedding(classes, latent)
        self.output_dim = 2 * width * (size // 4) ** 2 + latent

    def forward(self, x, y):
        return torch.cat((self.net(x), self.embed(y)), 1)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, condition):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.cond = nn.Linear(condition, cout)
        self.norm2 = nn.GroupNorm(4, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.conv1(F.silu(self.norm1(x))) + self.cond(c)[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class ConditionalUNet(nn.Module):
    """Shared architecture for the noise and velocity regressors."""

    def __init__(self, channels=1, classes=10, width=16):
        super().__init__()
        dim = 4 * width
        self.register_buffer(
            "frequencies", torch.exp(-math.log(10000) * torch.arange(dim // 2) / (dim // 2 - 1))
        )
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.label = nn.Embedding(classes, dim)
        self.stem = nn.Conv2d(channels, width, 3, padding=1)
        self.enc1 = ResidualBlock(width, width, dim)
        self.down1 = nn.Conv2d(width, 2 * width, 4, 2, 1)
        self.enc2 = ResidualBlock(2 * width, 2 * width, dim)
        self.down2 = nn.Conv2d(2 * width, 4 * width, 4, 2, 1)
        self.mid = ResidualBlock(4 * width, 4 * width, dim)
        self.dec2 = ResidualBlock(6 * width, 2 * width, dim)
        self.dec1 = ResidualBlock(3 * width, width, dim)
        self.out = nn.Conv2d(width, channels, 3, padding=1)

    def forward(self, x, t, y):
        angles = t[:, None] * 1000 * self.frequencies[None]
        c = self.time(torch.cat((angles.sin(), angles.cos()), 1)) + self.label(y)
        a = self.enc1(self.stem(x), c)
        b = self.enc2(self.down1(a), c)
        h = self.mid(self.down2(b), c)
        h = self.dec2(torch.cat((F.interpolate(h, size=b.shape[-2:], mode="nearest"), b), 1), c)
        h = self.dec1(torch.cat((F.interpolate(h, size=a.shape[-2:], mode="nearest"), a), 1), c)
        return self.out(F.silu(h))

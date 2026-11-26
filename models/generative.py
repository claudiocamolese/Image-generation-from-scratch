"""Conditional GAN, VAE, DDPM/DDIM and linear conditional flow matching.

No pretrained generative weights, diffusion libraries or ODE packages are used.
The older branch implementations/checkpoints remain in their original folders.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import Decoder, Encoder, ConditionalUNet


class GAN(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, latent=32, width=16, **_):
        super().__init__()
        self.latent = latent
        self.generator = Decoder(channels, size, classes, latent, width)
        self.encoder = Encoder(channels, size, classes, latent, width)
        self.discriminator = nn.Sequential(nn.Linear(self.encoder.output_dim, 128), nn.LeakyReLU(.2), nn.Linear(128, 1))

    def discriminate(self, x, y):
        return self.discriminator(self.encoder(x, y)).flatten()

    def sample(self, y, steps=1):
        return self.generator(torch.randn(len(y), self.latent, device=y.device), y)


class VAE(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, latent=32, width=16, **_):
        super().__init__()
        self.latent = latent
        self.encoder = Encoder(channels, size, classes, latent, width)
        self.posterior = nn.Linear(self.encoder.output_dim, 2 * latent)
        self.decoder = Decoder(channels, size, classes, latent, width)

    def objective(self, x, y):
        mu, logvar = self.posterior(self.encoder(x, y)).chunk(2, 1)
        logvar = logvar.clamp(-20, 10)
        z = mu + torch.exp(.5 * logvar) * torch.randn_like(mu)
        reconstruction = self.decoder(z, y)
        # Gaussian NLL with fixed variance 1, in nats/image, omitting D/2*log(2*pi).
        recon = .5 * (reconstruction - x).square().flatten(1).sum(1).mean()
        kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
        return recon + kl, {'reconstruction_nats': recon.detach(), 'kl_nats': kl.detach()}

    def sample(self, y, steps=1):
        return self.decoder(torch.randn(len(y), self.latent, device=y.device), y)


class Diffusion(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, width=16, timesteps=100, **_):
        super().__init__()
        self.channels, self.size, self.timesteps = channels, size, timesteps
        self.net = ConditionalUNet(channels, classes, width)
        t = torch.linspace(0, 1, timesteps + 1, dtype=torch.float64)
        abar = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=.999)
        self.register_buffer('alpha_bar', (1 - betas).cumprod(0).float())

    def objective(self, x, y):
        t = torch.randint(self.timesteps, (len(x),), device=x.device)
        a = self.alpha_bar[t][:, None, None, None]
        noise = torch.randn_like(x)
        prediction = self.net(a.sqrt() * x + (1 - a).sqrt() * noise, t / (self.timesteps - 1), y)
        loss = F.mse_loss(prediction, noise)
        return loss, {'noise_mse': loss.detach()}

    def sample(self, y, steps=50):
        if not 1 <= steps <= self.timesteps:
            raise ValueError('DDIM steps must be between 1 and timesteps')
        x = torch.randn(len(y), self.channels, self.size, self.size, device=y.device)
        times = torch.linspace(self.timesteps - 1, 0, steps, device=y.device).round().long()
        for i, t in enumerate(times):
            a = self.alpha_bar[t]
            previous = self.alpha_bar[times[i + 1]] if i + 1 < len(times) else x.new_tensor(1.)
            eps = self.net(x, (t / (self.timesteps - 1)).expand(len(y)), y)
            clean = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            # Deterministic DDIM, eta=0; last step returns the estimated clean image.
            x = previous.sqrt() * clean + (1 - previous).sqrt() * eps
        return x


class FlowMatching(nn.Module):
    def __init__(self, channels=1, size=28, classes=10, width=16, **_):
        super().__init__()
        self.channels, self.size = channels, size
        self.net = ConditionalUNet(channels, classes, width)

    def objective(self, x, y):
        noise = torch.randn_like(x)
        t = torch.rand(len(x), device=x.device)
        xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x
        loss = F.mse_loss(self.net(xt, t, y), x - noise)
        return loss, {'velocity_mse': loss.detach()}

    def sample(self, y, steps=25):
        if steps < 1:
            raise ValueError('Flow steps must be positive')
        x = torch.randn(len(y), self.channels, self.size, self.size, device=y.device)
        dt = 1 / steps
        # Fixed-count Heun avoids floating-point while-loop overshoot.
        for i in range(steps):
            t = x.new_full((len(y),), i * dt)
            v = self.net(x, t, y)
            v_next = self.net(x + dt * v, t + dt, y)
            x = x + .5 * dt * (v + v_next)
        return x.clamp(-1, 1)


MODELS = {'gan': GAN, 'vae': VAE, 'diffusion': Diffusion, 'flow': FlowMatching}


def build_model(method, config):
    return MODELS[method](**config)

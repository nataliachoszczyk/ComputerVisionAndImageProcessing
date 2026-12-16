"""Diffusion model of motions with shape [48, 15, 3]. The text of the user selects the motion."""
import math

import torch
from torch import nn

from data import FRAMES, MOTIONS, Joint

FEATURES = len(Joint) * 3


def text_to_label(text):
    """The index of the motion that the text names, for example "walk" or "a person jumps"."""
    found = [i for i, motion in enumerate(MOTIONS) if motion in text.lower()]
    if len(found) != 1:
        raise ValueError(f"The text must name one of these motions: {', '.join(MOTIONS)}.")
    return found[0]


def to_features(motions):
    """Pelvis position, and the other joints relative to the pelvis. Thus the path does not hide the pose."""
    pelvis = motions[..., Joint.PELVIS:Joint.PELVIS + 1, :]
    features = motions - pelvis
    features[..., Joint.PELVIS, :] = pelvis[..., 0, :]
    return features.flatten(-2)


def to_motions(features):
    """The inverse of to_features."""
    motions = features.unflatten(-1, (len(Joint), 3)).clone()
    pelvis = motions[..., Joint.PELVIS:Joint.PELVIS + 1, :].clone()
    motions = motions + pelvis
    motions[..., Joint.PELVIS, :] = pelvis[..., 0, :]
    return motions


class Denoiser(nn.Module):
    """Transformer with one token for each frame and one token for the diffusion step and the motion."""

    def __init__(self, width, layers, heads, dropout):
        super().__init__()
        self.width = width
        self.input = nn.Linear(FEATURES, width)
        self.position = nn.Parameter(torch.randn(1, FRAMES + 1, width) * 0.02)
        self.label = nn.Embedding(len(MOTIONS) + 1, width)  # the last label is "no condition"
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, FEATURES))

    def forward(self, x, step, label):
        frequencies = torch.exp(-math.log(10000) * torch.arange(self.width // 2, device=x.device) / (self.width // 2))
        angles = step[:, None] * frequencies
        condition = self.time(torch.cat([angles.sin(), angles.cos()], dim=1)) + self.label(label)
        tokens = torch.cat([condition[:, None], self.input(x)], dim=1) + self.position
        return self.output(self.transformer(tokens)[:, 1:])


class MotionDiffusion(nn.Module):
    """DDPM with a cosine noise schedule. The network predicts the clean motion."""

    def __init__(self, width=256, layers=6, heads=4, dropout=0.1, steps=100, drop_label=0.1, w_velocity=1.0):
        super().__init__()
        self.steps, self.drop_label, self.w_velocity = steps, drop_label, w_velocity
        self.denoiser = Denoiser(width, layers, heads, dropout)
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("std", torch.ones(FEATURES))
        curve = torch.cos((torch.arange(steps + 1) / steps + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def set_statistics(self, motions):
        features = to_features(motions)
        self.mean.copy_(features.mean(dim=(0, 1)))
        self.std.copy_(features.std(dim=(0, 1)))

    def loss(self, motions, label):
        clean = (to_features(motions) - self.mean) / self.std
        step = torch.randint(self.steps, (len(clean),), device=clean.device)
        alpha_bar = self.alpha_bar[step, None, None]
        noisy = alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * torch.randn_like(clean)
        # Some samples have no label, so that the model can use guidance in the generation.
        label = torch.where(torch.rand(len(label), device=label.device) < self.drop_label, len(MOTIONS), label)
        predicted = self.denoiser(noisy, step, label)
        position = (predicted - clean).square().mean()
        velocity = (predicted.diff(dim=1) - clean.diff(dim=1)).square().mean()
        return position + self.w_velocity * velocity

    @torch.no_grad()
    def sample(self, label, guidance=1.0):
        """Generate one motion for each label. A guidance above 1 makes the effect of the label stronger."""
        x = torch.randn(len(label), FRAMES, FEATURES, device=label.device)
        for i in reversed(range(self.steps)):
            step = torch.full_like(label, i)
            clean = self.denoiser(x, step, label)
            if guidance != 1:
                free = self.denoiser(x, step, torch.full_like(label, len(MOTIONS)))
                clean = free + guidance * (clean - free)
            if i == 0:
                return to_motions(clean * self.std + self.mean)
            beta, alpha_bar, previous = self.beta[i], self.alpha_bar[i], self.alpha_bar[i - 1]
            mean = (previous.sqrt() * beta * clean + (1 - beta).sqrt() * (1 - previous) * x) / (1 - alpha_bar)
            x = mean + (beta * (1 - previous) / (1 - alpha_bar)).sqrt() * torch.randn_like(x)

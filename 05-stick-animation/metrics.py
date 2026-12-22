"""Metrics of the task: Frechet Motion Distance, MPJPE and the variance between samples."""
import numpy as np
import torch
from scipy.linalg import sqrtm
from torch import nn

from data import FPS, MOTIONS, has_motion, mirror
from model import FEATURES, bone_lengths, to_features

LATENT = 32  # The test set has only 91 jumps, so the covariance of more features is not reliable.


class MotionEncoder(nn.Module):
    """Autoencoder of motions. FMD uses its latent vector as the features of a motion."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("std", torch.ones(FEATURES))
        self.register_buffer("latent_std", torch.ones(LATENT))
        self.encoder = nn.Sequential(
            nn.Conv1d(FEATURES, 128, 4, 2, 1), nn.GELU(), nn.Conv1d(128, 128, 4, 2, 1), nn.GELU(),
            nn.Conv1d(128, 128, 4, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 6, LATENT))
        self.decoder = nn.Sequential(
            nn.Linear(LATENT, 128 * 6), nn.Unflatten(1, (128, 6)), nn.GELU(),
            nn.ConvTranspose1d(128, 128, 4, 2, 1), nn.GELU(), nn.ConvTranspose1d(128, 128, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose1d(128, FEATURES, 4, 2, 1))

    def normalized(self, motions):
        return ((to_features(motions) - self.mean) / self.std).transpose(1, 2)

    def forward(self, motions):
        return self.encoder(self.normalized(motions)) / self.latent_std

    def loss(self, motions):
        target = self.normalized(motions)
        return (self.decoder(self.encoder(target)) - target).square().mean()


def train_encoder(sampler, path, steps=5000, seed=0):
    """Train the autoencoder on the train set. All experiments must use the same file, else their FMD values differ."""
    torch.manual_seed(seed)
    encoder = MotionEncoder().to(sampler.device)
    features = to_features(sampler.batch(4096)[0])
    encoder.mean.copy_(features.mean(dim=(0, 1)))
    encoder.std.copy_(features.std(dim=(0, 1)))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        loss = encoder.loss(sampler.batch(256)[0])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        # The scale of the latent vector is arbitrary. With a unit standard deviation, the FMD values are easy to read.
        encoder.latent_std.copy_(encoder(sampler.batch(4096)[0]).std(dim=0))
    print(f"encoder loss {loss.item():.4f}", flush=True)
    torch.save(encoder.state_dict(), path)


def load_encoder(path, device):
    encoder = MotionEncoder()
    encoder.load_state_dict(torch.load(path, map_location="cpu"))
    return encoder.to(device).eval()


@torch.no_grad()
def fmd(generated, real, encoder):
    """Frechet distance between the Gaussian distributions of the features."""
    a, b = [encoder(motions).double().cpu().numpy() for motions in (generated, real)]
    covariance_a, covariance_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(covariance_a @ covariance_b).real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(covariance_a + covariance_b - 2 * root))


def mpjpe(generated, real):
    """Mean joint error in mm between each real motion and the nearest generated motion.

    A generated motion has no target. Thus the error shows how well the samples cover the real motions.
    The value depends on the number of samples, so this number must be the same in all comparisons.
    """
    errors = [(generated - motion).norm(dim=-1).mean(dim=(1, 2)).min() for motion in real]
    return float(torch.stack(errors).mean()) * 1000


def variance(generated):
    """Variance between the samples in cm^2, as the mean of all frames, joints and axes."""
    return float(generated.var(dim=0).mean()) * 10000


def evaluate(generated, real, encoder):
    """Rows of the task table. The two arguments are lists with the motions of each label."""
    return [dict(motion=motion, FMD=fmd(a, b, encoder), MPJPE=mpjpe(a, b), Var=variance(a))
            for motion, a, b in zip(MOTIONS, generated, real)]


@torch.no_grad()
def quality(motions, train):
    """Checks that the metrics of the task do not show, one row for each label. The arguments are as in evaluate.

    - moves: the share of motions with a real walk or jump, with the rule that selects the windows of the data set.
    - bone: the standard deviation of the bone lengths in time, in mm. A real skeleton has constant lengths.
    - acceleration: the mean acceleration of the joints, in m/s^2. A motion with jitter has a larger value.
    - nearest: the mean joint error to the nearest train motion or its mirror, in mm. A value near 0 is a copy.
    """
    rows = []
    for motion, a, b in zip(MOTIONS, motions, train):
        rows.append(dict(
            moves=float(np.mean([has_motion(window, motion) for window in a.cpu().numpy()])),
            bone=float(bone_lengths(a).std(dim=1).mean()) * 1000,
            acceleration=float(a.diff(n=2, dim=1).norm(dim=-1).mean()) * FPS ** 2,
            nearest=mpjpe(torch.cat([b, mirror(b)]), a)))
    return rows


def summarize(scores, columns=("FMD", "MPJPE", "Var")):
    """The mean and the standard deviation over the seeds, one row for each source and motion."""
    table = scores.groupby(["source", "motion"], sort=False)[list(columns)].agg(["mean", "std"])
    table.columns = [f"{column} {statistic}" for column, statistic in table.columns]
    return table.unstack("motion").swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)


def relative_fmd(scores):
    """FMD divided by the FMD of the row "train", as the mean of walk and jump. It is the score that selects the model."""
    reference = scores[scores["source"] == "train"].set_index("motion")["FMD"]
    models = scores[~scores["source"].isin(["train", "real"])]
    ratio = models["FMD"] / models["motion"].map(reference)
    per_seed = ratio.groupby([models["source"], models["guidance"], models["seed"]], sort=False).mean()
    return per_seed.groupby(level=[0, 1], sort=False).agg(["mean", "std"])

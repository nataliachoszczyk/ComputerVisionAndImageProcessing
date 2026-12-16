"""Training of the diffusion model, the final evaluation, and the generation of an animation from a text."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import MOTIONS, Joint
from metrics import evaluate, load_encoder
from model import MotionDiffusion, text_to_label
from visualization import animate_skeletons

SAMPLES = 500  # generated motions of each type in the evaluation
# The joint order after a left-right mirror.
MIRROR = [Joint[j.name.replace("LEFT", "X").replace("RIGHT", "LEFT").replace("X", "RIGHT")] for j in Joint]


class Sampler:
    """Random batches of the train set. Half of each batch is walk and half is jump, because jumps are rare."""

    def __init__(self, path, device):
        file = np.load(path)
        motions, label, test = torch.from_numpy(file["motions"]), file["label"], file["test"]
        self.device = device
        self.train = [motions[(label == i) & ~test].to(device) for i in range(len(MOTIONS))]
        self.test = [motions[(label == i) & test].to(device) for i in range(len(MOTIONS))]

    def batch(self, size):
        count = size // len(MOTIONS)
        motions = torch.cat([part[torch.randint(len(part), (count,), device=self.device)] for part in self.train])
        # The mirror gives more variety. The person looks to +X, so the mirror changes the sign of Y.
        mirrored = motions[:, :, MIRROR] * torch.tensor([1.0, -1.0, 1.0], device=self.device)
        motions = torch.where(torch.rand(len(motions), 1, 1, 1, device=self.device) < 0.5, mirrored, motions)
        return motions, torch.arange(len(MOTIONS), device=self.device).repeat_interleave(count)

    def train_subset(self, count):
        """The first `count` motions of a fixed random order, for the reference values."""
        generator = torch.Generator().manual_seed(0)
        return [part[torch.randperm(len(part), generator=generator)[:count].to(self.device)] for part in self.train]


def generate(model, count, guidance=1.0, seed=0):
    """A list with `count` motions for each label."""
    torch.manual_seed(seed)
    device = model.mean.device
    return [model.sample(torch.full((count,), i, device=device), guidance) for i in range(len(MOTIONS))]


def run_experiment(codename, data, encoder_path, output, device, steps=50000, batch=256, lr=2e-4, ema=0.999,
                   eval_every=5000, guidance=1.0, deadline_hours=3.0, seed=0, samples=SAMPLES, **config):
    """Train one model and write the results to output/codename. `config` has the arguments of MotionDiffusion."""
    start = time.time()
    folder = Path(output) / codename
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    sampler = Sampler(data, device)
    encoder = load_encoder(encoder_path, device)
    model = MotionDiffusion(**config).to(device)
    model.set_statistics(sampler.batch(4096)[0])
    average = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    reference = sampler.train_subset(samples)
    history, losses = [], []
    for step in range(1, steps + 1):
        loss = model.loss(*sampler.batch(batch))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            decay = min(ema, step / (step + 10))
            for a, b in zip(average.parameters(), model.parameters()):
                a.lerp_(b, 1 - decay)
        losses.append(loss.detach())
        late = time.time() - start > deadline_hours * 3600
        if step % eval_every == 0 or step == steps or late:
            # The values during the training use the train set. The test set is only for the final evaluation.
            with torch.random.fork_rng(devices=[device] if "cuda" in str(device) else []):
                rows = evaluate(generate(average, samples, guidance), reference, encoder)
            mean_loss = torch.stack(losses).mean().item()
            losses = []
            history += [dict(step=step, loss=mean_loss, minutes=(time.time() - start) / 60, **row) for row in rows]
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            print(codename, step, f"loss {mean_loss:.4f}",
                  *[f"{r['motion']} FMD {r['FMD']:.2f} MPJPE {r['MPJPE']:.0f} Var {r['Var']:.0f}" for r in rows], flush=True)
            torch.save(dict(config=config, state=average.state_dict()), folder / "model.pt")
        if late:
            break
    generated = generate(average, samples, guidance, seed=1)
    # The row "train" shows the values of real motions of other persons. It is the reference for a good model.
    table = [dict(source=codename, **row) for row in evaluate(generated, sampler.test, encoder)]
    table += [dict(source="train", **row) for row in evaluate(reference, sampler.test, encoder)]
    table = pd.DataFrame(table)
    table.to_csv(folder / "summary.csv", index=False)
    print(table.to_string(), flush=True)
    for motion, motions in zip(MOTIONS, generated):
        animate_skeletons(motions[:3].cpu().numpy(), folder / f"{motion}.gif", [f"{motion} {i + 1}" for i in range(3)])
    return table


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu")
    model = MotionDiffusion(**checkpoint["config"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an animation of a stickman from a text.")
    parser.add_argument("text", help='for example "walk" or "jump"')
    parser.add_argument("--model", default="model.pt")
    parser.add_argument("--output", default="animation.gif")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    motion = load_model(args.model).sample(torch.tensor([text_to_label(args.text)]))[0]
    animate_skeletons([motion.numpy()], args.output, [args.text])

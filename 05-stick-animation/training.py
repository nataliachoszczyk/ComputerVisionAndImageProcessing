"""Training of the diffusion model, the final evaluation, and the generation of an animation from a text."""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import (MOTIONS, STRIDE, TEST_SUBJECTS, TUNE_SUBJECTS, Joint, drop_duplicates, has_motion, make_windows, mirror,
                  read_joints, recording_path, select_recordings)
from metrics import evaluate, load_encoder, quality
from model import MotionDiffusion, text_to_label
from visualization import animate_skeletons, draw_frames

SAMPLES = 500  # generated motions of each type in the evaluation
SPECIAL_JUMPS = r"twist|turn|360|180|terrain|side|angle|ledge|hop|backward|singing|box|high|height|stop|balance"


class Sampler:
    """Random batches of the train set. Half of each batch is walk and half is jump, because jumps are rare.

    With `tune`, the tune subjects are not in the train set, so that they can select the settings of the model.
    `dense` uses all windows of the jumps and not only each 12th frame. `scale` is the largest change of the body size.
    """

    def __init__(self, path, device, tune=False, dense=True, scale=0.0):
        file = np.load(path)
        motions, label, test = torch.from_numpy(file["motions"]), file["label"], file["test"]
        tuned = np.isin(file["subject"], list(TUNE_SUBJECTS))
        sparse = file["start"] % STRIDE == 0
        self.device, self.scale = device, scale

        def select(mask):
            return [motions[(label == i) & mask].to(device) for i in range(len(MOTIONS))]

        part = ~test & ~(tuned & tune)
        self.train = select(part & (sparse | dense))
        self.reference = select(part & sparse)
        self.tune = select(tuned & sparse)
        self.test = select(test)

    def batch(self, size):
        count = size // len(MOTIONS)
        motions = torch.cat([part[torch.randint(len(part), (count,), device=self.device)] for part in self.train])
        motions = torch.where(torch.rand(len(motions), 1, 1, 1, device=self.device) < 0.5, mirror(motions), motions)
        motions = motions * (1 + self.scale * (2 * torch.rand(len(motions), 1, 1, 1, device=self.device) - 1))
        return motions, torch.arange(len(MOTIONS), device=self.device).repeat_interleave(count)

    def train_subset(self, count):
        """The first `count` motions of a fixed random order, for the reference values."""
        generator = torch.Generator().manual_seed(0)
        return [part[torch.randperm(len(part), generator=generator)[:count].to(self.device)] for part in self.reference]


def generate(model, count, guidance=1.0, seed=0):
    """A list with `count` motions for each label."""
    torch.manual_seed(seed)
    device = model.mean.device
    return [model.sample(torch.full((count,), i, device=device), guidance) for i in range(len(MOTIONS))]


def run_experiment(codename, data, encoder_path, output, device, steps=50000, batch=256, lr=2e-4, ema=0.999,
                   eval_every=5000, guidances=(1.0,), deadline_hours=3.0, seed=0, samples=SAMPLES, tune=True, dense=True,
                   scale=0.0, **config):
    """Train one model and write the results to output/codename. `config` has the arguments of MotionDiffusion.

    With `tune`, all metrics use the tune subjects. Without it, the model trains on all train subjects, and only the
    final evaluation uses the test set.
    """
    start = time.time()
    folder = Path(output) / codename
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    sampler = Sampler(data, device, tune, dense, scale)
    encoder = load_encoder(encoder_path, device)
    model = MotionDiffusion(**config).to(device)
    model.set_statistics(sampler.batch(4096)[0])
    average = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled="cuda" in str(device))
    reference = sampler.train_subset(samples)
    real = sampler.tune if tune else sampler.test
    history, losses = [], []
    for step in range(1, steps + 1):
        loss = model.loss(*sampler.batch(batch))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            decay = min(ema, step / (step + 10))
            for a, b in zip(average.parameters(), model.parameters()):
                a.lerp_(b, 1 - decay)
        losses.append(loss.detach())
        late = time.time() - start > deadline_hours * 3600
        if step % eval_every == 0 or step == steps or late:
            with torch.random.fork_rng(devices=[device] if "cuda" in str(device) else []):
                rows = evaluate(generate(average, samples), sampler.tune if tune else reference, encoder)
            mean_loss = torch.stack(losses).mean().item()
            losses = []
            history += [dict(step=step, loss=mean_loss, minutes=(time.time() - start) / 60, **row) for row in rows]
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            print(codename, step, f"loss {mean_loss:.4f}",
                  *[f"{r['motion']} FMD {r['FMD']:.2f} MPJPE {r['MPJPE']:.0f} Var {r['Var']:.0f}" for r in rows], flush=True)
            torch.save(dict(config=config, state=average.state_dict()), folder / "model.pt")
        if late:
            break
    table = []
    for guidance in guidances:
        generated = generate(average, samples, guidance, seed=1)
        table += [dict(source=codename, guidance=guidance, **row, **checks) for row, checks in
                  zip(evaluate(generated, real, encoder), quality(generated, sampler.train))]
    # The row "train" shows the values of real motions of other persons. It is the reference for a good model.
    # The row "real" shows the checks of the motions of the tune or test subjects.
    table += [dict(source="train", **row) for row in evaluate(reference, real, encoder)]
    table += [dict(source="real", motion=motion, **checks) for motion, checks in zip(MOTIONS, quality(real, sampler.train))]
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


def evaluate_models(paths, data, encoder_path, output, device, tune, guidances=(1.0,), seeds=(1, 2, 3), samples=SAMPLES):
    """Compare trained models with several random seeds of the generation. `paths` has the model file of each codename.

    With `tune`, the real motions are those of the tune subjects, else those of the test subjects.
    """
    sampler = Sampler(data, device, tune)
    encoder = load_encoder(encoder_path, device)
    real, reference = sampler.tune if tune else sampler.test, sampler.train_subset(samples)
    table = []

    def add(source, motions, **keys):
        rows = zip(evaluate(motions, real, encoder), quality(motions, sampler.train))
        table.extend(dict(source=source, **keys, **row, **checks) for row, checks in rows)
        pd.DataFrame(table).to_csv(output, index=False)

    add("real", real)
    # `nearest` of this row is 0, because these motions are a part of the train set.
    add("train", reference)
    for codename, path in paths.items():
        model = load_model(path, device)
        for guidance in guidances:
            for seed in seeds:
                add(codename, generate(model, samples, guidance, seed), guidance=guidance, seed=seed)
        print(codename, "done", flush=True)
    return pd.DataFrame(table)


def make_figures(model_path, data, output, device, count=3, seed=1):
    """GIF files and frame images of generated motions and of real test motions, for the report."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generated = generate(load_model(model_path, device), count, seed=seed)
    real = Sampler(data, device).test
    torch.manual_seed(seed)
    real = [part[torch.randperm(len(part), device=device)[:count]] for part in real]
    for source, motions in (("generated", generated), ("real", real)):
        for motion, group in zip(MOTIONS, motions):
            group = group.cpu().numpy()
            animate_skeletons(group, output / f"{source}-{motion}.gif", [f"{source} {motion} {i + 1}" for i in range(count)])
            draw_frames(group[0], output / f"{source}-{motion}.png", f"{source} {motion}")


def example_scores(motions, motion):
    """The score of each motion as a clear example, and its forward movement, pelvis lift and motion check.

    Random examples are often jumps in place, which do not look like a jump. Thus the best walks have the
    longest forward movement, and the best jumps go forward and have a flight phase and the highest lift of the pelvis.
    A good example also stays in the axes of the drawing (-1.5 m to 1.5 m).
    """
    pelvis = motions[:, :, Joint.PELVIS]
    forward = pelvis[:, -1, 0] - pelvis[:, 0, 0]
    lift = pelvis[:, :, 2].max(axis=1) - np.median(pelvis[:, :, 2], axis=1)
    moves = np.array([has_motion(window, motion) for window in motions]) & (np.abs(motions).max(axis=(1, 2, 3)) < 1.5)
    score = np.where(moves, forward, -np.inf) if motion == "walk" else np.where(moves & (forward > 0.3), lift, -np.inf)
    return score, forward, lift, moves


def make_examples(model_path, output, device, count=3, candidates=100, seed=2):
    """GIF files of clear examples of the final model, and a table with all candidates."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generated = generate(load_model(model_path, device), candidates, seed=seed)
    table = []
    for motion, motions in zip(MOTIONS, generated):
        motions = motions.cpu().numpy()
        score, forward, lift, moves = example_scores(motions, motion)
        best = np.argsort(-score)[:count]
        table.append(pd.DataFrame(dict(motion=motion, forward=forward, lift=lift, moves=moves,
                                       selected=np.isin(np.arange(candidates), best))))
        titles = [f"generated {motion} {i + 1}" for i in range(count)]
        animate_skeletons(motions[best], output / f"examples-{motion}.gif", titles)
        draw_frames(motions[best[0]], output / f"examples-{motion}.png", f"generated {motion}")
    table = pd.concat(table, ignore_index=True)
    table.to_csv(output / "examples.csv", index=False)
    return table


def make_train_examples(root, output, count=3, recordings=40):
    """GIF files of clear real examples of the train set, with the selection of make_examples.

    Each example comes from a different person. `recordings` limits the walk recordings, because there are many.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = select_recordings(root)
    table = table[~table["subject"].isin(TEST_SUBJECTS)]
    # Many jump recordings show special jumps (twists, turns, uneven terrain). The plain jumps are better examples.
    special = table["description"].str.contains(SPECIAL_JUMPS, case=False)
    table = table[(table["motion"] == "walk") | ~special]
    table = drop_duplicates(table.groupby("motion").head(recordings), root)
    for motion in MOTIONS:
        best = {}
        for name, subject in table.loc[table["motion"] == motion, ["name", "subject"]].itertuples(index=False):
            windows, _ = make_windows(read_joints(recording_path(name, root)), motion, STRIDE)
            if len(windows):
                score = example_scores(windows, motion)[0]
                if score.max() > best.get(subject, (-np.inf,))[0]:
                    best[subject] = (score.max(), windows[score.argmax()])
        best = sorted(best.values(), key=lambda item: -item[0])[:count]
        titles = [f"train {motion} {i + 1}" for i in range(count)]
        animate_skeletons([window for _, window in best], output / f"real-{motion}.gif", titles)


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

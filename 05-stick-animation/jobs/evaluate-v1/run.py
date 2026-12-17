"""Compare all models of the second and third group on the tune subjects, with 3 random seeds of the generation."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
OUT = "/kaggle/working"
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]
# One list for each GPU. train-v3e has 10 times more diffusion steps, so it is the slowest model.
PLAN = [["train-v2a", "train-v2b", "train-v2c", "train-v2d", "train-v2e", "train-v2f", "train-v2g", "train-v2h",
         "train-v3a", "train-v3b", "train-v3c"],
        ["train-v3d", "train-v3f", "train-v3g", "train-v3e"]]


def run(codenames, gpu):
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from training import evaluate_models

    torch.cuda.set_device(gpu)
    inputs = Path("/kaggle/input")
    models = {path.parent.name: path for path in inputs.rglob("model.pt")}
    evaluate_models({name: models[name] for name in codenames}, next(inputs.rglob("motions.npz")),
                    next(inputs.rglob("encoder.pt")), f"{OUT}/scores-{gpu}.csv", f"cuda:{gpu}", tune=True,
                    guidances=(1.0, 1.5, 2.5))


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import pandas as pd
    import torch

    assert torch.cuda.device_count() >= len(PLAN), "no GPU: check the machine of the job"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    context = torch.multiprocessing.get_context("spawn")
    processes = [context.Process(target=run, args=(codenames, gpu)) for gpu, codenames in enumerate(PLAN)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    parts = [pd.read_csv(path) for path in sorted(Path(OUT).glob("scores-*.csv"))]
    pd.concat(parts).drop_duplicates().to_csv(f"{OUT}/scores.csv", index=False)
    print("exit codes", [process.exitcode for process in processes])

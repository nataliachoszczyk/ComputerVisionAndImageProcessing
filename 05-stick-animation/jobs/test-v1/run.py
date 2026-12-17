"""The table of the task on the test subjects with 3 random seeds, the figures of the final model, and a test of the text command."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
OUT = "/kaggle/working"
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]
FINAL = "final-v1a"  # The tune results selected it before this job.
CODENAMES = ["final-v1a", "final-v1b", "final-v1c", "train-v1a", "train-v1b"]

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from training import evaluate_models, make_figures

    assert torch.cuda.is_available(), "no GPU: check the machine of the job"
    inputs = Path("/kaggle/input")
    models = {path.parent.name: path for path in inputs.rglob("model.pt")}
    data, encoder = next(inputs.rglob("motions.npz")), next(inputs.rglob("encoder.pt"))
    table = evaluate_models({name: models[name] for name in CODENAMES}, data, encoder, f"{OUT}/scores.csv", "cuda", tune=False)
    print(table.groupby(["source", "motion"], sort=False)[["FMD", "MPJPE", "Var"]].agg(["mean", "std"]).round(2).to_string())
    make_figures(models[FINAL], data, f"{OUT}/figures", "cuda")
    for text in ["walk", "a person jumps"]:
        command = [sys.executable, f"{CLONE}/{PROJECT}/training.py", text, "--model", str(models[FINAL]), "--seed", "0",
                   "--output", f"{OUT}/figures/text-{text.split()[-1]}.gif"]
        subprocess.run(command, check=True)
    print("done", flush=True)

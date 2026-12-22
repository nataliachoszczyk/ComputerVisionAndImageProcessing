"""Experiments on the tune subjects: the augmentation, the target of the network and the model size."""
import subprocess
import sys
import traceback
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
OUT = "/kaggle/working"
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]
VARIANTS = {
    "train-v2e": dict(scale=0.1),
    "train-v2f": dict(predict_noise=True),
    "train-v2g": dict(width=128, layers=4),
    "train-v2h": dict(width=384, layers=8),
}
PLAN = [["train-v2h", "train-v2g"], ["train-v2e", "train-v2f"]]  # one list for each GPU
SETTINGS = dict(steps=40000, deadline_hours=1.5, guidances=(1.0, 1.5, 2.5))


def run(codenames, gpu, data, encoder):
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from training import run_experiment

    torch.cuda.set_device(gpu)
    for codename in codenames:
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            run_experiment(codename, data, encoder, OUT, f"cuda:{gpu}", **{**SETTINGS, **VARIANTS[codename]})
        except Exception:
            print(f"{codename} failed", flush=True)
            traceback.print_exc()
            Path(f"{OUT}/{codename}").mkdir(exist_ok=True)
            Path(f"{OUT}/{codename}/error.txt").write_text(traceback.format_exc())


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() >= len(PLAN), "no GPU: check the machine of the job"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    data = str(next(Path("/kaggle/input").rglob("motions.npz")))
    encoder = str(next(Path("/kaggle/input").rglob("encoder.pt")))  # All experiments use the encoder of train-v1ab.
    context = torch.multiprocessing.get_context("spawn")
    processes = [context.Process(target=run, args=(codenames, gpu, data, encoder)) for gpu, codenames in enumerate(PLAN)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    print("exit codes", [process.exitcode for process in processes])

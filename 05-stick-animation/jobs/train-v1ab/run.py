"""First full training: the base model and a variant without the velocity loss. It also trains the encoder of FMD."""
import subprocess
import sys
import traceback
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
OUT = "/kaggle/working"
ENCODER = f"{OUT}/encoder.pt"  # The next jobs must use this file.
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]
VARIANTS = {
    "train-v1a": dict(),
    "train-v1b": dict(w_velocity=0.0),
}
PLAN = [["train-v1a"], ["train-v1b"]]  # one list for each GPU
SETTINGS = dict(steps=50000, deadline_hours=2.5)


def run(codenames, gpu, data):
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from training import run_experiment

    torch.cuda.set_device(gpu)
    for codename in codenames:
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            run_experiment(codename, data, ENCODER, OUT, f"cuda:{gpu}", **{**SETTINGS, **VARIANTS[codename]})
        except Exception:
            print(f"{codename} failed", flush=True)
            traceback.print_exc()
            Path(f"{OUT}/{codename}").mkdir(exist_ok=True)
            Path(f"{OUT}/{codename}/error.txt").write_text(traceback.format_exc())


# A new process imports this file again, so the clone and the start must be only in the main process.
if __name__ == "__main__":
    import torch

    assert torch.cuda.device_count() >= len(PLAN), "no GPU: check the machine of the job"
    print("torch", torch.__version__, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from metrics import train_encoder
    from training import Sampler

    data = str(next(Path("/kaggle/input").rglob("motions.npz")))
    # The encoder is trained once here, so that the two processes use the same file.
    train_encoder(Sampler(data, "cuda:0"), ENCODER)
    context = torch.multiprocessing.get_context("spawn")
    processes = [context.Process(target=run, args=(codenames, gpu, data)) for gpu, codenames in enumerate(PLAN)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    print("exit codes", [process.exitcode for process in processes])

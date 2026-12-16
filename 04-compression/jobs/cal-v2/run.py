"""Calibrate the weights of the angle loss: direct optimization (variant B) on the 10 tune meshes only, 6 weight pairs."""
import subprocess
import sys
import traceback
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro4"
PROJECT = "04-compression"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
DATA = "/kaggle/temp/data"
OUT = "/kaggle/working"
PACKAGES = ["trimesh==5.2.4", "fast-simplification==0.2.0", "rtree==1.4.1", "huggingface_hub==2.7.0"]
VARIANTS = {
    "cal-v2-0.01-0.1": dict(variant="b", mode="opt", w_normal=0.01, w_smooth=0.1),
    "cal-v2-0.01-1.0": dict(variant="b", mode="opt", w_normal=0.01, w_smooth=1.0),
    "cal-v2-0.05-0.1": dict(variant="b", mode="opt", w_normal=0.05, w_smooth=0.1),
    "cal-v2-0.05-1.0": dict(variant="b", mode="opt", w_normal=0.05, w_smooth=1.0),
    "cal-v2-0.2-0.1": dict(variant="b", mode="opt", w_normal=0.2, w_smooth=0.1),
    "cal-v2-0.2-1.0": dict(variant="b", mode="opt", w_normal=0.2, w_smooth=1.0),
}
PLAN = [["cal-v2-0.01-0.1", "cal-v2-0.05-0.1", "cal-v2-0.2-0.1"], ["cal-v2-0.01-1.0", "cal-v2-0.05-1.0", "cal-v2-0.2-1.0"]]  # one list for each GPU
SETTINGS = dict(opt_steps=1000, deadline_hours=1)


def run(codenames, gpu):
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from data import read_index
    from training import run_experiment, tune_names

    torch.cuda.set_device(gpu)
    tune = tune_names(read_index(DATA))
    for codename in codenames:
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            run_experiment(codename, DATA, OUT, f"cuda:{gpu}", **{**SETTINGS, **VARIANTS[codename]}, names=tune)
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
    # The data is prepared once here, so that the two processes do not write the same files.
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from data import prepare

    prepare(DATA)
    # Not a Pool: a Pool waits without end if the system stops one of its processes.
    context = torch.multiprocessing.get_context("spawn")
    processes = [context.Process(target=run, args=(codenames, gpu)) for gpu, codenames in enumerate(PLAN)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    print("exit codes", [process.exitcode for process in processes])

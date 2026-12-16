"""Smoke test of the full path on 8 meshes with few steps: variant A, variant B and the direct optimization."""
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
# One change for each variant. The base is gnn-v1b.
VARIANTS = {
    "smoke-v1a": dict(variant="a"),
    "smoke-v1b": dict(variant="b"),
    "smoke-v1o": dict(variant="b", mode="opt"),
}
PLAN = [["smoke-v1a", "smoke-v1o"], ["smoke-v1b"]]  # one list for each GPU
SETTINGS = dict(steps=40, eval_every=20, opt_steps=20, deadline_hours=1, names={"chair_0901", "sofa_0701", "toilet_0356", "desk_0205", "chair_0976", "sofa_0770", "chair_0984", "toilet_0393"})


def run(codenames, gpu):
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import torch
    from training import run_experiment

    torch.cuda.set_device(gpu)
    for codename in codenames:
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            run_experiment(codename, DATA, OUT, f"cuda:{gpu}", **{**SETTINGS, **VARIANTS[codename]})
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

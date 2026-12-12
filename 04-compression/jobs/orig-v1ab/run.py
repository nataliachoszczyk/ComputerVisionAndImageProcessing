"""Network on the original mesh: vertex weights for the QEM of MeshLab, trained with ES. CPU job, 4 cores."""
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
PACKAGES = ["trimesh==5.2.4", "fast-simplification==0.2.0", "rtree==1.4.1", "huggingface_hub==2.7.0",
            "pymeshlab==2025.7.post1"]
# One change for each variant. The base is orig-v1a.
VARIANTS = {
    "orig-v1a": dict(invariant=False),
    "orig-v1b": dict(invariant=True),
}
SETTINGS = dict(generations=500, population=32, sigma=0.05, lr=0.02, batch=8, hidden=16, layers=2, eval_every=20,
                deadline_hours=2.0, workers=4)

if __name__ == "__main__":
    import torch

    print("torch", torch.__version__, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    import numpy as np
    from data import prepare
    from simplify import load_sample, proxy, relative, simplify, train_es

    index = {row["name"]: row for row in prepare(DATA)}
    # Early check: the value 0 on all vertices must give the result of MeshLab without weights.
    sample = load_sample(DATA, index["sofa_0770"], False)
    check = relative(sample, proxy(sample, simplify(sample["original"], sample["target"], np.zeros(len(sample["original"].vertices)))))
    print("check of equal weights", check, flush=True)
    assert 0.9 < check < 1.1, "equal weights do not give the result without weights"

    for codename, change in VARIANTS.items():
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            train_es(codename, DATA, OUT, **{**SETTINGS, **change})
        except Exception:
            print(f"{codename} failed", flush=True)
            traceback.print_exc()
            Path(f"{OUT}/{codename}").mkdir(exist_ok=True)
            Path(f"{OUT}/{codename}/error.txt").write_text(traceback.format_exc())

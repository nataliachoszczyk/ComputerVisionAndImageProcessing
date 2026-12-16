"""Network on the original mesh without QEM: the vertex values select the kept vertices (vertex clustering). CPU job, 4 cores."""
import subprocess
import sys
import traceback
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro4-select"
PROJECT = "04-compression"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
DATA = "/kaggle/temp/data"
OUT = "/kaggle/working"
PACKAGES = ["trimesh==5.2.4", "fast-simplification==0.2.0", "rtree==1.4.1", "huggingface_hub==2.7.0",
            "pymeshlab==2025.7.post1"]
# sel-v1a: the network learns a correction of the best simple rule (it starts from the rule).
# sel-v1b: the network alone, from a random start.
VARIANTS = {
    "sel-v1a": dict(prior_name="lap-area"),
    "sel-v1b": dict(prior_name=None),
}
SETTINGS = dict(generations=600, population=32, sigma=0.05, lr=0.02, batch=None, hidden=16, layers=2, invariant=False,
                eval_every=10, deadline_hours=4.5, workers=4, method="select", log_fitness=True)

if __name__ == "__main__":
    import torch

    print("torch", torch.__version__, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from data import prepare
    from simplify import cluster, load_sample, prior

    index = {row["name"]: row for row in prepare(DATA)}
    # Early check: the clustering must reach the target face count.
    sample = load_sample(DATA, index["sofa_0770"], False)
    faces = len(cluster(sample["original"], sample["target"], prior(sample, "lap-area")).faces)
    print("check of the face count", faces, "target", sample["target"], flush=True)
    assert 0.8 * sample["target"] <= faces <= sample["target"], "the clustering does not reach the target"

    for codename, change in VARIANTS.items():
        # An error in one experiment must not stop the job: Kaggle deletes all output of a failed job.
        try:
            from simplify import train_es
            train_es(codename, DATA, OUT, **{**SETTINGS, **change})
        except Exception:
            print(f"{codename} failed", flush=True)
            traceback.print_exc()
            Path(f"{OUT}/{codename}").mkdir(exist_ok=True)
            Path(f"{OUT}/{codename}/error.txt").write_text(traceback.format_exc())

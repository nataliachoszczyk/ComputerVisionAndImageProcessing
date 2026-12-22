"""Clear examples of walks and jumps of the final model, seen from the side, for the report."""
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
OUT = "/kaggle/working"
FINAL = "final-v1a"
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from training import make_examples

    model = next(path for path in Path("/kaggle/input").rglob("model.pt") if path.parent.name == FINAL)
    table = make_examples(model, f"{OUT}/figures-v1", "cpu")
    print(table.groupby("motion")[["forward", "lift", "moves"]].describe().T.round(2).to_string())
    print(table[table["selected"]].round(2).to_string())
    print("done", flush=True)

"""Download all walk and jump recordings and convert them to windows of shape [48, 15, 3]. More jump windows than data-v1. CPU job."""
import subprocess
import sys

REPO = "https://github.com/nataliachoszczyk/ComputerVisionAndImageProcessing.git"
BRANCH = "pro5"
PROJECT = "05-stick-animation"
CLONE = "/tmp/repo"  # Not in the output folder, so the clone is not an output.
PACKAGES = ["bvhio==1.5.4", "xlrd==2.0.2"]

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--filter=blob:none", "--sparse", REPO, CLONE], check=True)
    subprocess.run(["git", "-C", CLONE, "sparse-checkout", "set", PROJECT], check=True)
    print("commit", subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    sys.path.insert(0, f"{CLONE}/{PROJECT}")
    from data import prepare

    table = prepare("/kaggle/temp/data", "/kaggle/working")
    print(table.groupby(["motion", "split"])["windows"].agg(["count", "sum"]))

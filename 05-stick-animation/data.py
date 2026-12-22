"""CMU motion capture: selection of the walk and jump recordings, and conversion to windows of shape [48, 15, 3]."""
import hashlib
import re
from enum import IntEnum
from multiprocessing import Pool
from pathlib import Path

import bvhio
import numpy as np
import pandas as pd
import requests

URL = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master"
INDEX = "cmu-mocap-index-spreadsheet.xls"
MOTIONS = ["walk", "jump"]
FPS = 24
FRAMES = 48
STRIDE = 12  # frames between the starts of two windows
JUMP_STRIDE = 2  # for the jumps of the train set, because they are rare
METERS = 0.0254 / 0.45  # length unit of the CMU skeletons

# All BVH files give 120 fps, but these subjects have 60 fps. The CMU web page gives 60 fps for 74, 75 and 77.
# It gives 120 fps for 141 and 143, but then the jumps of these subjects fall with 4 times the gravity.
SUBJECTS_60_FPS = {74, 75, 77, 141, 143}

# The split is by subject, so that the windows of one person are not in the two parts.
# The first 5 subjects have jump and walk recordings. The other subjects have only walk recordings.
TEST_SUBJECTS = {13, 82, 83, 141, 142, 7, 35, 104, 139}

# These subjects of the train set select the settings of the model. The final model also uses them for the training.
TUNE_SUBJECTS = {16, 81, 85, 124, 131}

# A recording with one of these words has a second action or is not a walk or a jump. Thus its label is not clear.
MIXED = re.compile(
    r"\brun|\bjog|kick|punch|squat|\bsit\b|sitting|stairs|ladder|climb|playground|handstand|stepstool|\bover\b|crawl|"
    r"pick|carry|object|grab|catch|shake|-five|conversation|attack|dance|vignettes|drink|chopping|sweeping|"
    r"basketball|football|jumping jacks|sidewalk|stretch(?! walk)")


class Joint(IntEnum):
    """The joints of the task, in the order of the task."""
    HEAD = 0
    NECK = 1
    PELVIS = 2
    RIGHT_SHOULDER = 3
    RIGHT_ELBOW = 4
    RIGHT_WRIST = 5
    LEFT_SHOULDER = 6
    LEFT_ELBOW = 7
    LEFT_WRIST = 8
    RIGHT_HIP = 9
    RIGHT_KNEE = 10
    RIGHT_ANKLE = 11
    LEFT_HIP = 12
    LEFT_KNEE = 13
    LEFT_ANKLE = 14


# The joint order after a left-right mirror.
MIRROR = [Joint[j.name.replace("LEFT", "X").replace("RIGHT", "LEFT").replace("X", "RIGHT")] for j in Joint]

# The connections of the joints, from the code of the task.
BONES = [
    (Joint.PELVIS, Joint.NECK),
    (Joint.NECK, Joint.HEAD),
    (Joint.NECK, Joint.RIGHT_SHOULDER),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW),
    (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    (Joint.NECK, Joint.LEFT_SHOULDER),
    (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW),
    (Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    (Joint.PELVIS, Joint.RIGHT_HIP),
    (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
    (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
    (Joint.PELVIS, Joint.LEFT_HIP),
    (Joint.LEFT_HIP, Joint.LEFT_KNEE),
    (Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
]

# Neck1 is at the height of the shoulders. The joint Neck of the BVH files is lower, at the top of the spine.
BVH_NAMES = ["Head", "Neck1", "Hips", "RightArm", "RightForeArm", "RightHand", "LeftArm", "LeftForeArm", "LeftHand",
             "RightUpLeg", "RightLeg", "RightFoot", "LeftUpLeg", "LeftLeg", "LeftFoot"]


def download(name, path):
    """Download one file of the dataset. Skip the work if the file exists."""
    path = Path(path)
    if not path.exists():
        response = requests.get(f"{URL}/{name}", timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return path


def motion_of(description):
    """The motion of a recording from its description, or None."""
    text = description.lower()
    found = [motion for motion in MOTIONS if motion in text]
    return found[0] if len(found) == 1 and not MIXED.search(text) else None


def select_recordings(root):
    """The walk and jump recordings from the spreadsheet of the dataset."""
    table = pd.read_excel(download(INDEX, Path(root) / INDEX), header=None, usecols=[0, 1], dtype=str)
    table.columns = ["name", "description"]
    table = table[table["name"].str.fullmatch(r"\d+_\d+", na=False)].dropna()
    table["motion"] = table["description"].map(motion_of)
    table["subject"] = table["name"].str.split("_").str[0].astype(int)
    return table.dropna(subset="motion").reset_index(drop=True)


def recording_path(name, root):
    """The local BVH file of a recording. Download it if it does not exist."""
    return download(f"data/{name.split('_')[0].zfill(3)}/{name}.bvh", Path(root) / "bvh" / f"{name}.bvh")


def drop_duplicates(table, root):
    """Keep one copy of each motion. The dataset has the same motion with different names, for example subjects 91 and 105."""
    motions = [recording_path(name, root).read_text().split("Frame Time")[1] for name in table["name"]]
    hashes = pd.Series([hashlib.md5(motion.encode()).hexdigest() for motion in motions], index=table.index)
    return table[~hashes.duplicated()].reset_index(drop=True)


def read_joints(path):
    """Joint positions in meters with shape [T, 15, 3] at 24 fps. The Z axis is up, as in the drawing code of the task."""
    bvh = bvhio.readAsBvh(str(path))
    source_fps = 60 if int(Path(path).stem.split("_")[0]) in SUBJECTS_60_FPS else 120
    # Frame 0 is a T-pose that is not a part of the recorded motion. 60 fps is not a multiple of 24 fps,
    # so a time between two source frames gets the mean of the two.
    times = np.arange(1, bvh.FrameCount - 0.9, source_fps / FPS)
    frames = np.concatenate([np.floor(times), np.ceil(times)]).astype(int)
    # The conversion of all source frames is slow, so keep only the necessary frames.
    for joint, _, _ in bvh.Root.layout():
        joint.Keyframes = [joint.Keyframes[frame] for frame in frames]
    root = bvhio.convertBvhToHierarchy(bvh.Root)
    joints = {joint.Name: joint for joint, _, _ in root.layout()}
    head_length = next(joint for joint, _, _ in bvh.Root.layout() if joint.Name == "Head").getLength()
    positions = []
    for i in range(len(frames)):
        root.loadPose(i)
        points = [joints[name].PositionWorld for name in BVH_NAMES]
        # The joint Head is at the base of the skull. The end of this bone is in the head.
        points[Joint.HEAD] = joints["Head"].pointToWorld((0, head_length, 0))
        positions.append([(p.x, -p.z, p.y) for p in points])
    return np.array(positions, dtype=np.float32).reshape(2, -1, len(Joint), 3).mean(axis=0) * METERS


def normalize(window):
    """Turn the person to the +X direction in the first frame and put the mean pelvis position at the origin."""
    left = window[0, Joint.LEFT_HIP] - window[0, Joint.RIGHT_HIP]
    angle = np.arctan2(-left[0], left[1])
    c, s = np.cos(-angle), np.sin(-angle)
    rotated = window @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float32)
    return rotated - rotated[:, Joint.PELVIS].mean(axis=0)


def mirror(motions):
    """Change left and right. The person looks to +X, so the sign of Y changes. The argument is a torch tensor."""
    return motions[..., MIRROR, :] * motions.new_tensor([1.0, -1.0, 1.0])


def has_motion(window, motion):
    """Tell if the window shows the motion. The recordings also have parts where the person only stands."""
    if motion == "walk":
        steps = np.diff(window[:, Joint.PELVIS, :2], axis=0)
        return np.linalg.norm(steps, axis=1).sum() > 0.5
    # In the flight phase, the body falls with the acceleration of gravity (-9.8 m/s^2). In a walk, it stays above -4.
    # This rule does not depend on the ground, which is not flat in some recordings.
    height = window[:, [Joint.PELVIS, Joint.NECK], 2].mean(axis=1)
    acceleration = (height[4:] - 2 * height[2:-2] + height[:-4]) * (FPS / 2) ** 2
    smooth = np.convolve(acceleration, np.ones(3) / 3, mode="valid")
    return smooth[5:-5].min() < -6  # the jump must not be at the window border


def make_windows(joints, motion, stride):
    """All windows of one recording that show the motion, and their first frames."""
    starts = [i for i in range(0, len(joints) - FRAMES + 1, stride) if has_motion(joints[i:i + FRAMES], motion)]
    windows = [normalize(joints[i:i + FRAMES]) for i in starts]
    return np.array(windows, dtype=np.float32).reshape(-1, FRAMES, len(Joint), 3), np.array(starts, dtype=int)


def recording_windows(task):
    """The windows of one recording. One argument, because Pool.map gives only one."""
    name, motion, split, root = task
    stride = JUMP_STRIDE if (motion, split) == ("jump", "train") else STRIDE
    return make_windows(read_joints(recording_path(name, root)), motion, stride)


def prepare(root, output, limit=None):
    """Convert all recordings. Write output/motions.npz and output/recordings.csv (one row for each recording).

    `limit` is the number of recordings of each motion, for a short test.
    """
    table = select_recordings(root)
    if limit:
        table = table.groupby("motion").head(limit)
    table = drop_duplicates(table, root)
    table["split"] = np.where(table["subject"].isin(TEST_SUBJECTS), "test", "train")
    with Pool() as pool:
        tasks = [(row.name, row.motion, row.split, root) for row in table.itertuples(index=False)]
        windows, starts = zip(*pool.map(recording_windows, tasks, chunksize=1))
    table["windows"] = [len(w) for w in windows]
    Path(output).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(output) / "recordings.csv", index=False)
    # One value for each window. `recording` is the row in recordings.csv and `start` is the first frame.
    recording = np.repeat(np.arange(len(table)), table["windows"])
    np.savez(Path(output) / "motions.npz", motions=np.concatenate(windows), recording=recording,
             start=np.concatenate(starts), subject=table["subject"].to_numpy()[recording],
             label=table["motion"].map(MOTIONS.index).to_numpy()[recording],
             test=(table["split"] == "test").to_numpy()[recording])
    return table

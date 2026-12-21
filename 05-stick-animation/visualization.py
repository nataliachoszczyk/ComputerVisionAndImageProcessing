"""Drawing of the stickman. The animation comes from the code of the task."""
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from data import BONES, FPS

SIDE_VIEW = (10, -90)  # elevation and azimuth: the +X direction, where the person looks, goes to the right


def setup_axes(ax, title, view=None):
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-1.5, 1.5)
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(title)
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")
    if view:
        ax.view_init(*view)


def animate_skeletons(motions, output_filename, titles, fps=FPS, view=None):
    """Save a GIF with one 3D stickman for each motion, side by side. Each motion has the shape [T, 15, 3]."""
    fig = plt.figure(figsize=(5 * len(motions), 5))
    artists = []
    for i, title in enumerate(titles):
        ax = fig.add_subplot(1, len(motions), i + 1, projection="3d")
        setup_axes(ax, title, view)
        points = ax.scatter([], [], [], c="red", s=20, zorder=3)
        lines = [ax.plot([], [], [], c="blue", lw=2, zorder=2)[0] for _ in BONES]
        artists.append((points, lines))

    def update(frame):
        for motion, (points, lines) in zip(motions, artists):
            points._offsets3d = tuple(motion[frame].T)
            for line, connection in zip(lines, BONES):
                line.set_data_3d(*motion[frame][list(connection)].T)

    anim = animation.FuncAnimation(fig, update, frames=len(motions[0]), blit=False, interval=1000 / fps)
    anim.save(output_filename, writer="pillow", fps=fps)
    plt.close(fig)


def draw_frames(motion, output_filename, title, count=8, view=None):
    """Save one image with `count` frames of the motion, from the first frame to the last frame."""
    fig = plt.figure(figsize=(3 * count, 3.4))
    for i, frame in enumerate(np.linspace(0, len(motion) - 1, count).round().astype(int)):
        ax = fig.add_subplot(1, count, i + 1, projection="3d")
        setup_axes(ax, f"{title}, frame {frame}", view)
        ax.scatter(*motion[frame].T, c="red", s=8)
        for connection in BONES:
            ax.plot(*motion[frame][list(connection)].T, c="blue", lw=2)
    fig.savefig(output_filename, dpi=60, bbox_inches="tight")
    plt.close(fig)


def plot_histories(results, codenames, metric="FMD"):
    """The metric during the training for each motion, one line for each codename."""
    import pandas as pd

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for codename, label in codenames.items():
        history = pd.read_csv(f"{results}/{codename}/history.csv")
        for ax, (motion, part) in zip(axes, history.groupby("motion", sort=False)):
            ax.plot(part["step"], part[metric], marker="o", label=label)
            ax.set(title=f"{motion}: {metric}", xlabel="step")
    axes[0].legend()
    fig.tight_layout()
    return fig

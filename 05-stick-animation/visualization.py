"""Drawing of the stickman. The connections and the animation come from the code of the task."""
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from data import FPS, Joint

JOINT_CONNECTIONS = [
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


def setup_axes(ax, title):
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_zlim(-1.5, 1.5)
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(title)
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")


def animate_skeletons(motions, output_filename, titles, fps=FPS):
    """Save a GIF with one 3D stickman for each motion, side by side. Each motion has the shape [T, 15, 3]."""
    fig = plt.figure(figsize=(5 * len(motions), 5))
    artists = []
    for i, title in enumerate(titles):
        ax = fig.add_subplot(1, len(motions), i + 1, projection="3d")
        setup_axes(ax, title)
        points = ax.scatter([], [], [], c="red", s=20, zorder=3)
        lines = [ax.plot([], [], [], c="blue", lw=2, zorder=2)[0] for _ in JOINT_CONNECTIONS]
        artists.append((points, lines))

    def update(frame):
        for motion, (points, lines) in zip(motions, artists):
            points._offsets3d = tuple(motion[frame].T)
            for line, connection in zip(lines, JOINT_CONNECTIONS):
                line.set_data_3d(*motion[frame][list(connection)].T)

    anim = animation.FuncAnimation(fig, update, frames=len(motions[0]), blit=False, interval=1000 / fps)
    anim.save(output_filename, writer="pillow", fps=fps)
    plt.close(fig)


def draw_frames(motion, output_filename, title, count=8):
    """Save one image with `count` frames of the motion, from the first frame to the last frame."""
    fig = plt.figure(figsize=(3 * count, 3.4))
    for i, frame in enumerate(np.linspace(0, len(motion) - 1, count).round().astype(int)):
        ax = fig.add_subplot(1, count, i + 1, projection="3d")
        setup_axes(ax, f"{title}, frame {frame}")
        ax.scatter(*motion[frame].T, c="red", s=8)
        for connection in JOINT_CONNECTIONS:
            ax.plot(*motion[frame][list(connection)].T, c="blue", lw=2)
    fig.savefig(output_filename, dpi=60, bbox_inches="tight")
    plt.close(fig)

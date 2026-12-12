"""Figures for the report: renders of the meshes and the quality against the compression ratio."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from data import load_ply

LIGHT = np.array([0.4, -0.6, 0.7]) / np.linalg.norm([0.4, -0.6, 0.7])
VIEW = dict(elev=20, azim=-60)


def draw_mesh(ax, mesh, title=None, edges=False):
    """Flat shading with one directional light. The light uses |cos|, so a face with a wrong orientation is not black."""
    shade = 0.25 + 0.75 * np.abs(mesh.face_normals @ LIGHT)
    colors = np.clip(np.array([0.55, 0.7, 0.85])[None] * shade[:, None], 0, 1)
    collection = Poly3DCollection(mesh.vertices[mesh.faces], facecolors=colors,
                                  edgecolors=(0, 0, 0, 0.25) if edges else "none", linewidths=0.2)
    ax.add_collection3d(collection)
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(**VIEW)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8)


def mesh_grid(rows, columns, out, edges=True):
    """rows: list of (row label, [mesh path for each column]). columns: titles. One render for each cell."""
    fig = plt.figure(figsize=(2.2 * len(columns), 2.2 * len(rows)))
    for i, (label, paths) in enumerate(rows):
        for j, path in enumerate(paths):
            ax = fig.add_subplot(len(rows), len(columns), i * len(columns) + j + 1, projection="3d")
            mesh = load_ply(path)
            title = f"{columns[j]}\n{len(mesh.faces)} faces" if i == 0 else f"{len(mesh.faces)} faces"
            draw_mesh(ax, mesh, title, edges)
            if j == 0:
                ax.text2D(-0.15, 0.5, label, transform=ax.transAxes, rotation=90, va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def rate_distortion(curve, points, out, split="test"):
    """Mean Chamfer distance and RMSE angle against the mean compression ratio.

    curve: CSV of metrics.qem_curve. points: dict label -> (CSV of results, column of the compression ratio).
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    qem = pd.read_csv(curve)
    qem = qem[qem.split == split].groupby("method")[["ratio", "chamfer", "rmse_angle_deg"]].mean().sort_values("ratio")
    for ax, metric, label in zip(axes, ["chamfer", "rmse_angle_deg"], ["Chamfer distance (sum)", "RMSE angle (deg)"]):
        ax.plot(qem.ratio, qem[metric], "o-", color="0.4", label="QEM of the task")
        for name, (path, column) in points.items():
            data = pd.read_csv(path)
            data = data[data.split == split]
            ax.plot(data[column].mean(), data[metric].mean(), "*", markersize=12, label=name)
        ax.set_xlabel("compression ratio")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path("data/meshes")
    names = ["chair_0984", "table_0490", "toilet_0393"]
    mesh_grid([(n, [root / n / "original.ply", root / n / "qem10.ply", root / n / "qem025.ply"]) for n in names],
              ["original", "QEM 10%", "QEM 2.5%"], "C:/Users/Mikolaj/AppData/Local/Temp/claude/s/873532430591/scratchpad/grid.png")

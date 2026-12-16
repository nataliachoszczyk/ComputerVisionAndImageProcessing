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


def rate_distortion(curve, points, out):
    """Mean Chamfer distances and RMSE angle on the test meshes against the mean compression ratio.

    curve: CSV of metrics.qem_curve. points: dict label -> (test rows of a method, column of the compression ratio).
    """
    metrics = ["chamfer_vertices", "chamfer", "rmse_angle_deg"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    qem = pd.read_csv(curve)
    qem = qem[qem.split == "test"].groupby("method")[["ratio", *metrics]].mean().sort_values("ratio")
    labels = ["Chamfer, vertices (sum)", "Chamfer, surface (sum)", "RMSE angle (deg)"]
    for ax, metric, label in zip(axes, metrics, labels):
        ax.plot(qem.ratio, qem[metric], "o-", color="0.4", label="QEM of the task (decimate_mesh)")
        for name, (data, column) in points.items():
            ax.plot(data[column].mean(), data[metric].mean(), "*", markersize=12, label=name)
        ax.set_xlabel("compression ratio")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    # Below the panels: in a panel, the legend covers the QEM curve.
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def test_rows(csv_path, method=None):
    """The test rows of one result file, with one row for each mesh."""
    frame = pd.read_csv(csv_path)
    frame = frame[frame.split == "test"] if "split" in frame else frame
    if method:
        frame = frame[frame.method == method]
    return frame.set_index("name").sort_index()


def task_table(methods, out_md):
    """The table of the task. methods: list of (row suffix, label of the summary rows, test rows of the method).
    The first method is decimate_mesh. Chamfer (vertices) is the main form; Chamfer (surface) uses 10000 samples."""
    columns = ["faces", "ratio", "ratio_stored", "chamfer_vertices", "chamfer", "rmse_angle_deg"]
    frames = [(suffix, label, frame.assign(ratio_stored=frame.get("ratio_stored", frame.ratio))[columns])
              for suffix, label, frame in methods]
    lines = ["| Mesh | Faces | Compression ratio (file) | Compression ratio (stored) | Chamfer (vertices) "
             "| Chamfer (surface) | RMSE angle (deg) |", "|---|---:|---:|---:|---:|---:|---:|"]
    cells = lambda v: f"{v.faces:.0f} | {v.ratio:.2f} | {v.ratio_stored:.2f} | {v.chamfer_vertices:.2f} | {v.chamfer:.2f} | {v.rmse_angle_deg:.2f}"
    for name in frames[0][2].index:
        lines += [f"| {name}_{suffix} | {cells(frame.loc[name])} |" for suffix, _, frame in frames]
    for statistic in ("mean", "median"):
        lines += [f"| **{statistic} {label}** | {cells(frame.agg(statistic))} |" for _, label, frame in frames]
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_report(run, root, out, baselines_csv, modes=(("a+", "A+"), ("b", "B")), only=None):
    """All results of the report for one trained run of training.py and each mode (base mesh): final scores,
    the table of the task and renders of the 10 test meshes. only: render these test meshes in one figure."""
    from training import final_evaluation

    run, root, out = Path(run), Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meshes = root / "meshes"
    for variant, label in modes:
        tag = f"final-{variant.replace('+', 'plus')}"
        final_csv = run / f"{tag}.csv"
        if not final_csv.exists():
            final_evaluation(run, root, orient=True, guard=True, tag=tag, variant=variant)
        task_table([("qem10", "QEM 10%", test_rows(baselines_csv, "qem10")), ("net", "network", test_rows(final_csv))],
                   out / f"table-{tag}.md")
        final = pd.read_csv(final_csv).set_index("name")
        names = sorted(final[final.split == "test"].index)
        # With the 10% base, the stored mesh has the geometry of QEM 10%, so only the 2.5% base gets its own column.
        base = variant == "b"
        columns = ["original", "QEM 10% (task)", *(["stored base (QEM 2.5%)"] if base else []), "network output"]
        output = lambda n: run / tag / (f"{n}.ply" if final.used_network[n] else f"plain/{n}.ply")
        parts = {f"test-meshes-{tag}.png": only} if only else \
            {f"test-meshes-{tag}-{k + 1}.png": part for k, part in enumerate([names[:5], names[5:]])}
        for file, part in parts.items():
            mesh_grid([(n, [meshes / n / "original.ply", meshes / n / "qem10.ply",
                            *([meshes / n / "qem025.ply"] if base else []), output(n)])
                       for n in part], columns, out / file)


def report_plot(results, out):
    """The quality against the compression ratio for the two solutions of the report (test meshes).
    The ratio of the stored file includes the codes and the guard byte."""
    results = Path(results)
    meshlab = results / "orig-v1ab" / "orig-v1a" / "final-local.csv"
    aplus = results / "enc-v4ab" / "enc-v4b"
    select = results / "sel-v1ab" / "sel-v1a" / "final.csv"
    points = {"solution 1: network on decimate_mesh": (test_rows(aplus / "final-aplus.csv"), "ratio_stored"),
              "network without QEM": (test_rows(select, "net10"), "ratio"),
              "MeshLab QEM without a network": (test_rows(meshlab, "meshlab10"), "ratio"),
              "solution 2: MeshLab + network": (test_rows(meshlab, "net10-guard"), "ratio")}
    rate_distortion(results / "qem-curve" / "qem-curve.csv", points, Path(out) / "rate-distortion.png")


def simplify_report(run, root, out):
    """Renders of the 10 test meshes for the network on the original mesh (simplify.py), and the metrics of
    this local run. The QEM order is very sensitive to small numerical differences of the platform. Thus the
    local outputs can be different from final.csv of Kaggle, and the guard uses the local metrics."""
    import tempfile

    from data import read_index, save_ply
    from metrics import evaluate
    from simplify import load_net, load_sample, run_mesh, simplify

    run, root, out = Path(run), Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net, config = load_net(run)
    rows = [row for row in read_index(root) if row["split"] == "test"]
    names = sorted(row["name"] for row in rows)
    columns = ["original", "QEM 10% (task)", "MeshLab QEM 10%", "MeshLab + network (guard)"]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            name, original = row["name"], root / "meshes" / row["name"] / "original.ply"
            sample = load_sample(root, row, config["invariant"])
            scores = {}
            for method, mesh in [("meshlab10", simplify(sample["original"], sample["target"])), ("net10", run_mesh(net, sample))]:
                save_ply(mesh, Path(tmp) / f"{name}-{method}.ply")
                scores[method] = evaluate(original, Path(tmp) / f"{name}-{method}.ply")
            use_net = all(scores["net10"][k] <= scores["meshlab10"][k] for k in ("chamfer", "rmse_angle_deg"))
            scores["net10-guard"] = scores["net10" if use_net else "meshlab10"]
            (Path(tmp) / f"{name}-net10-guard.ply").write_bytes((Path(tmp) / f"{name}-{'net10' if use_net else 'meshlab10'}.ply").read_bytes())
            results += [dict(name=name, method=method, **values) for method, values in scores.items()]
        for k, part in enumerate([names[:5], names[5:]]):
            mesh_grid([(n, [root / "meshes" / n / "original.ply", root / "meshes" / n / "qem10.ply",
                            Path(tmp) / f"{n}-meshlab10.ply", Path(tmp) / f"{n}-net10-guard.ply"]) for n in part],
                      columns, out / f"test-meshes-meshlab-{k + 1}.png")
    pd.DataFrame(results).to_csv(run / "final-local.csv", index=False)

if __name__ == "__main__":
    import sys

    make_report(sys.argv[1], "data", sys.argv[2], "results/baselines/baselines.csv")
    report_plot("results", sys.argv[2])

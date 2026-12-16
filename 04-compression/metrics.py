"""The metrics of the task: compression ratio, Chamfer distance and angular RMSE of the normals."""
import csv
import os
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

SAMPLES = 10000  # the same number as in compute_normal_error of the task
SEED = 0


def compression_ratio(original_path, compressed_path):
    """File size without compression divided by the file size with compression."""
    return os.path.getsize(original_path) / os.path.getsize(compressed_path)


def chamfer(mesh_a, mesh_b, samples=SAMPLES, seed=SEED):
    """Lecture W07, slide 26: sum of squared nearest-neighbour distances, in the two directions.

    The formula is for point sets, so both surfaces get the same number of random points with a fixed seed.
    """
    a, _ = trimesh.sample.sample_surface(mesh_a, samples, seed=seed)
    b, _ = trimesh.sample.sample_surface(mesh_b, samples, seed=seed + 1)
    a_to_b, _ = cKDTree(b).query(a)
    b_to_a, _ = cKDTree(a).query(b)
    return float(np.sum(a_to_b ** 2) + np.sum(b_to_a ** 2))


def chamfer_vertices(mesh_a, mesh_b):
    """The formula of lecture W07, slide 26, on all vertices of the two meshes, without sampling (the choice of the lecturer)."""
    a, b = np.asarray(mesh_a.vertices), np.asarray(mesh_b.vertices)
    a_to_b, _ = cKDTree(b).query(a)
    b_to_a, _ = cKDTree(a).query(b)
    return float(np.sum(a_to_b ** 2) + np.sum(b_to_a ** 2))


def add_vertex_chamfer(csv_path, output_of, root="data"):
    """Add the column chamfer_vertices to a result file. output_of(row) gives the path of the output mesh."""
    import pandas as pd

    from data import load_ply

    frame = pd.read_csv(csv_path)
    frame["chamfer_vertices"] = [
        chamfer_vertices(load_ply(Path(root) / "meshes" / row["name"] / "original.ply"), load_ply(output_of(row)))
        for _, row in frame.iterrows()]
    frame.to_csv(csv_path, index=False)
    return frame


def compute_normal_error(mesh_orig, mesh_comp, num_samples=10000):
    """The code of the task, without changes."""
    # Sample strictly inside faces
    # (avoiding edges/vertices where face assignment is ambiguous)
    points, face_indices = trimesh.sample.sample_surface(mesh_orig, num_samples)
    normals_orig = mesh_orig.face_normals[face_indices]

    # Find closest points on the compressed mesh
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, points)
    normals_comp = mesh_comp.face_normals[closest_faces]

    # Filter out zero-length normals
    valid = ((np.linalg.norm(normals_orig, axis=1) > 1e-6) &
             (np.linalg.norm(normals_comp, axis=1) > 1e-6))
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]

    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))

    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg ** 2)))
    }


def evaluate(original_path, output_path, stored_path=None):
    """All metrics of one compressed mesh. stored_path is the file that is kept (the base mesh of variant B)."""
    from data import load_ply

    original, output = load_ply(original_path), load_ply(output_path)
    # compute_normal_error samples with the shared generator of trimesh. A fixed seed makes the runs repeatable.
    trimesh.util._RANDOM_DEFAULT = np.random.default_rng(SEED)
    normals = compute_normal_error(original, output)
    return dict(
        faces=len(output.faces),
        ratio=compression_ratio(original_path, output_path),
        ratio_stored=compression_ratio(original_path, stored_path or output_path),
        chamfer=chamfer(original, output),
        chamfer_vertices=chamfer_vertices(original, output),
        rmse_angle_deg=normals["rmse_angle_deg"],
        mean_angle_deg=normals["mean_angle_deg"],
    )


def baselines(root, out_csv):
    """The methods without a network on all meshes: QEM 10%, QEM 2.5%, and QEM 2.5% with a subdivision."""
    from data import load_ply, read_index, save_ply, subdivide

    root = Path(root)
    rows = []
    for row in read_index(root):
        folder = root / "meshes" / row["name"]
        save_ply(subdivide(load_ply(folder / "qem025.ply")), folder / "qem025_sub.ply")
        for method, output, stored in [("qem10", "qem10", None), ("qem025", "qem025", None), ("qem025-sub", "qem025_sub", "qem025")]:
            scores = evaluate(folder / "original.ply", folder / f"{output}.ply", stored and folder / f"{stored}.ply")
            rows.append(dict(name=row["name"], split=row["split"], method=method, **scores))
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def qem_curve(root, out_csv, ratios=(0.025, 0.05, 0.1, 0.2, 0.3, 0.5)):
    """QEM of the task at more ratios: the quality against the compression ratio, without a network."""
    import tempfile

    from data import decimate_mesh, read_index, save_ply

    root = Path(root)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in read_index(root):
            source = next((root / "source").rglob(row["name"] + ".off"))
            for ratio in ratios:
                # The same rule as in data.prepare for meshes that are too small.
                mesh = decimate_mesh(source, Path(tmp) / "raw.ply", ratio=max(ratio, 4.5 / int(row["original_faces"])))
                save_ply(mesh, Path(tmp) / "qem.ply")
                scores = evaluate(root / "meshes" / row["name"] / "original.ply", Path(tmp) / "qem.ply")
                rows.append(dict(name=row["name"], split=row["split"], method=f"qem-{ratio}", **scores))
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    import sys

    baselines(sys.argv[1], sys.argv[2])

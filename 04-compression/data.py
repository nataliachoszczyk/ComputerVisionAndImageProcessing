"""ModelNet10_small: download, split, QEM decimation of the task, and binary PLY files."""
import csv
from pathlib import Path

import numpy as np
import trimesh
from huggingface_hub import snapshot_download

DATASET = "MichielBontenbal/ModelNet10_small"
RATIOS = {"qem10": 0.10, "qem025": 0.025}  # variant A uses qem10, variant B uses qem025 as the base mesh


def decimate_mesh(input_path, output_path, ratio=0.10, normalize=True):
    """The script of the task, without changes."""
    mesh = trimesh.load(input_path, force='mesh')

    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    # 2. Compute target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)

    if target_faces < 4:
        raise ValueError(f"Mesh is too small to decimate further "
                         f"(currently {current_faces} faces).")

    # 3. Quadric Error Metrics (QEM) decimation
    mesh_simplified = (
        mesh.simplify_quadric_decimation(face_count=target_faces))

    # 4. Optional normalization to [-1, 1]^3 bounding box
    if normalize:
        mesh_simplified.vertices -= mesh_simplified.bounding_box.centroid
        max_extent = mesh_simplified.extents.max()
        if max_extent > 0:
            mesh_simplified.vertices /= (max_extent / 2.0)

    mesh_simplified.export(output_path)
    return mesh_simplified


def clean_normalized(input_path):
    """The original mesh with the same cleaning and normalization as in decimate_mesh, but without QEM."""
    mesh = trimesh.load(input_path, force='mesh')
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.vertices -= mesh.bounding_box.centroid
    max_extent = mesh.extents.max()
    if max_extent > 0:
        mesh.vertices /= (max_extent / 2.0)
    return mesh


def save_ply(mesh, path):
    """Binary PLY with only the vertices and the faces, so that the file size depends only on the two counts."""
    trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(path, encoding="binary")


def save_stored(mesh, codes, path):
    """Binary PLY of the stored mesh with the int8 codes of the encoder as extra vertex properties.

    The file size is 12 + code_size bytes for each vertex, 13 bytes for each face and a header.
    """
    vertex_type = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + [(f"c{i}", "i1") for i in range(codes.shape[1])]
    vertices = np.empty(len(mesh.vertices), dtype=vertex_type)
    for i, axis in enumerate("xyz"):
        vertices[axis] = mesh.vertices[:, i]
    for i in range(codes.shape[1]):
        vertices[f"c{i}"] = codes[:, i]
    faces = np.empty(len(mesh.faces), dtype=[("n", "u1"), ("v", "<i4", (3,))])
    faces["n"], faces["v"] = 3, mesh.faces
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}",
              "property float x", "property float y", "property float z",
              *[f"property char c{i}" for i in range(codes.shape[1])],
              f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(vertices.tobytes())
        f.write(faces.tobytes())


def subdivide(mesh):
    """Midpoint subdivision: each triangle becomes 4 triangles. The new vertices come after the old vertices."""
    vertices, faces = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
    return trimesh.Trimesh(vertices, faces, process=False)


def load_ply(path):
    return trimesh.load(path, force="mesh", process=False)


def split(source):
    """The first 4 models of each class (by number) are train, the last model is test."""
    rows = []
    for folder in sorted({p.parent for p in Path(source).rglob("*.off")}):
        files = sorted(folder.glob("*.off"))
        for i, path in enumerate(files):
            rows.append(dict(name=path.stem, category=folder.name, split="test" if i == len(files) - 1 else "train", path=path))
    return rows


def prepare(root):
    """Make root/meshes/<name>/{original,qem10,qem025}.ply and root/meshes.csv. Skip the work if the CSV exists."""
    root = Path(root)
    index = root / "meshes.csv"
    if index.exists():
        return read_index(root)
    source = snapshot_download(DATASET, repo_type="dataset", local_dir=root / "source", allow_patterns=["*.off"])
    rows = []
    for row in split(source):
        folder = root / "meshes" / row["name"]
        folder.mkdir(parents=True, exist_ok=True)
        original = clean_normalized(row["path"])
        save_ply(original, folder / "original.ply")
        out = dict(name=row["name"], category=row["category"], split=row["split"],
                   original_faces=len(original.faces), original_vertices=len(original.vertices))
        for key, ratio in RATIOS.items():
            # Some train meshes are so small that 2.5% gives fewer than 4 faces. They get the smallest valid target.
            ratio = max(ratio, 4.5 / len(original.faces))
            mesh = decimate_mesh(row["path"], folder / f"{key}.tmp.ply", ratio=ratio)
            (folder / f"{key}.tmp.ply").unlink()
            save_ply(mesh, folder / f"{key}.ply")
            out[f"{key}_target"] = int(len(original.faces) * ratio)
            out[f"{key}_faces"] = len(mesh.faces)
        rows.append(out)
    with open(index, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return read_index(root)


def read_index(root):
    with open(Path(root) / "meshes.csv", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    import sys

    for row in prepare(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data"):
        print(row)

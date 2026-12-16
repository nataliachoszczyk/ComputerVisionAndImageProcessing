"""The network on the original mesh: a weight for each vertex steers a QEM simplification to 10% of the faces.

The pipeline keeps steps 1, 2 and 4 of decimate_mesh (cleaning, target face count, normalization).
Step 3 is the QEM of MeshLab with per-vertex weights, because the QEM of trimesh has no weights.
A high weight makes the collapse of a vertex more expensive, so the network selects the parts to keep.
MeshLab maps the vertex values linearly from their own minimum and maximum to the weights. Two unused anchor
vertices fix this range to [-MAX_LOG, MAX_LOG], so the value 0 on all vertices gives equal weights.
The collapse order is not differentiable, so an evolution strategy (ES) trains the network.

The method "select" has no QEM: the network values alone select the vertices to keep (see `cluster`).
"""
import csv
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

import numpy as np
import pymeshlab
import torch
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from data import load_ply, prepare, save_ply
from metrics import chamfer_vertices, evaluate
from model import Layer, edge_index, vertex_features
from training import tune_names

TARGET_RATIO = 0.10
PROXY_SAMPLES = 5000
CHAMFER_EPS = 1e-4  # mean squared distance that counts as no error, so a nearly lossless mesh does not give a large ratio
ANGLE_EPS = 1.0  # degrees, for the same reason
VERTEX_EPS = 0.01  # Chamfer sum on vertices, for the same reason
MAX_LOG = float(np.log(100.0))  # range of the network output and of the anchor vertices


def normalize(mesh):
    """Step 4 of decimate_mesh: the simplified mesh goes into the [-1, 1]^3 box."""
    vertices = mesh.vertices - mesh.bounding_box.centroid
    max_extent = mesh.extents.max()
    if max_extent > 0:
        vertices = vertices / (max_extent / 2.0)
    return trimesh.Trimesh(vertices, mesh.faces, process=False)


def simplify(mesh, target, values=None):
    """QEM of MeshLab to `target` faces. `values` in [-MAX_LOG, MAX_LOG] for each vertex: higher keeps more.

    Without values, this is the method without a network.
    """
    if values is None:
        data = pymeshlab.Mesh(mesh.vertices, mesh.faces)
    else:
        anchors = np.repeat(mesh.vertices.mean(0, keepdims=True), 2, axis=0)
        data = pymeshlab.Mesh(np.concatenate([mesh.vertices, anchors]), mesh.faces,
                              v_scalar_array=np.concatenate([np.asarray(values, dtype=np.float64), [-MAX_LOG, MAX_LOG]]))
    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(data)
    meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), qualityweight=values is not None)
    out = meshes.current_mesh()
    result = trimesh.Trimesh(out.vertex_matrix(), out.face_matrix(), process=False)
    result.remove_unreferenced_vertices()
    return normalize(result)


def _clustered_faces(mesh, graph, seeds):
    """Move each vertex to the nearest seed along the edges. Faces with two equal corners or without a seed go away."""
    _, _, source = dijkstra(graph, directed=False, indices=seeds, min_only=True, return_predecessors=True)
    faces = source[mesh.faces]
    keep = (faces >= 0).all(1) & (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return faces[np.sort(first)]


def cluster(mesh, target, values):
    """Simplification without QEM (vertex clustering): keep the vertices with the highest values, and move each other
    vertex to the nearest kept vertex along the edges. A binary search finds the largest number of kept vertices
    that gives at most `target` faces. The kept vertices stay at their original positions."""
    edges = mesh.edges_unique
    length = np.maximum(mesh.edges_unique_length, 1e-12)  # a zero weight is no edge for scipy
    n = len(mesh.vertices)
    graph = coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    order = np.argsort(-np.asarray(values), kind="stable")
    low, high, best = 1, n, None
    while low <= high:
        k = (low + high) // 2
        faces = _clustered_faces(mesh, graph, order[:k])
        if len(faces) <= target:
            if len(faces) > 0:
                best = faces
            low = k + 1
        else:
            high = k - 1
    if best is None:  # no count of kept vertices gives between 1 and `target` faces
        best = _clustered_faces(mesh, graph, order[:low])
    result = trimesh.Trimesh(mesh.vertices, best, process=False)
    result.remove_unreferenced_vertices()
    return normalize(result)


def original_features(mesh, invariant=False):
    """Features of each vertex of the original mesh.

    Not invariant: vertex normal (3), vector to the mean of the neighbours (3), mean edge length, spread of the
    face normals, log degree. Invariant: the two vectors become their length and their dot product.
    Both add: boundary flag, log vertex area, log area of the connected part of the vertex.
    """
    base = vertex_features(mesh, use_position=False).numpy()[:, :9]
    normal, laplacian, rest = base[:, :3], base[:, 3:6], base[:, 6:9]
    if invariant:
        scale = np.maximum(rest[:, :1], 1e-9)
        vectors = np.concatenate([np.linalg.norm(laplacian, axis=1, keepdims=True) / scale,
                                  np.sum(laplacian * normal, axis=1, keepdims=True) / scale], axis=1)
    else:
        vectors = np.concatenate([normal, laplacian], axis=1)
    n, faces = len(mesh.vertices), mesh.faces

    edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    boundary = np.zeros(n)
    boundary[edges[counts == 1].ravel()] = 1

    vertex_area = np.bincount(faces.ravel(), np.repeat(mesh.area_faces / 3, 3), n)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    part_area = np.bincount(labels, mesh.area_faces)
    vertex_part = np.zeros(n, dtype=int)
    vertex_part[faces.ravel()] = np.repeat(labels, 3)

    extras = np.stack([boundary, np.log(vertex_area + 1e-9), np.log(part_area[vertex_part] + 1e-9)], axis=1)
    rest = np.concatenate([np.log(rest[:, :1] + 1e-9), rest[:, 1:]], axis=1)
    return torch.as_tensor(np.concatenate([vectors, rest, extras], axis=1), dtype=torch.float32)


def feature_count(invariant=False):
    return (2 if invariant else 6) + 3 + 3


class WeightNet(nn.Module):
    """Gives the value of each vertex of the original for `simplify`. The start is 0 for all vertices (equal weights)."""

    def __init__(self, in_features, hidden=16, layers=2, max_log=MAX_LOG, zero_head=True):
        super().__init__()
        self.max_log = float(max_log)
        self.encoder = nn.Sequential(nn.Linear(in_features, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, 1)
        # "select" needs a random start: equal values give an arbitrary choice of the kept vertices.
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, features, edges):
        h = self.encoder(features)
        for layer in self.layers:
            h = layer(h, edges)
        return self.max_log * torch.tanh(self.head(h)).squeeze(1)


def load_sample(root, row, invariant, vertex=False):
    original = load_ply(Path(root) / "meshes" / row["name"] / "original.ply")
    points, face_index = trimesh.sample.sample_surface(original, PROXY_SAMPLES, seed=11)
    features = original_features(original, invariant)
    sample = dict(name=row["name"], original=original, target=int(len(original.faces) * TARGET_RATIO),
                  features=(features - features.mean(0)) / (features.std(0) + 1e-6), edges=edge_index(original),
                  points=points, normals=original.face_normals[face_index], tree=cKDTree(points), vertex=vertex)
    sample["base"] = proxy(sample, simplify(original, sample["target"]))
    return sample


def proxy(sample, mesh):
    """Fast forms of the two task metrics, for the training only.

    Chamfer: mean squared distance in the two directions. Angle: RMSE of the angle between the normal of each
    original sample and the normal of the nearest output sample (the task uses the nearest face instead).
    With sample["vertex"], the third value is the Chamfer distance on all vertices (the main form of the report).
    """
    points, face_index = trimesh.sample.sample_surface(mesh, 2 * PROXY_SAMPLES, seed=12)
    to_out, nearest = cKDTree(points).query(sample["points"])
    to_orig, _ = sample["tree"].query(points)
    dots = np.clip(np.sum(sample["normals"] * mesh.face_normals[face_index][nearest], axis=1), -1, 1)
    scores = (float(np.mean(to_out ** 2) + np.mean(to_orig ** 2)), float(np.sqrt(np.mean(np.degrees(np.arccos(dots)) ** 2))))
    return scores + (chamfer_vertices(sample["original"], mesh),) if sample["vertex"] else scores


def relative(sample, scores):
    """Mean of the ratios of the proxy metrics to the method without a network. Below 1 is better."""
    eps = (CHAMFER_EPS, ANGLE_EPS, VERTEX_EPS)[:len(scores)]
    return float(np.mean([(x + e) / (x0 + e) for x, x0, e in zip(scores, sample["base"], eps)]))


def predict(net, sample):
    with torch.no_grad():
        return net(sample["features"], sample["edges"]).numpy()


def prior(sample, name):
    """A rule without a network for "select": the length of the vector to the mean of the neighbours plus half the
    log vertex area (standardized features). It was the best simple rule on the train meshes."""
    if name is None:
        return 0.0
    f = sample["features"].numpy()
    return np.linalg.norm(f[:, 3:6], axis=1) + 0.5 * f[:, 10]


def run_mesh(net, sample, method="meshlab", prior_name=None):
    if method == "select":
        return cluster(sample["original"], sample["target"], predict(net, sample) + prior(sample, prior_name))
    return simplify(sample["original"], sample["target"], predict(net, sample))


# The worker processes keep the meshes and one network, so that each task sends only a parameter vector.
_WORKER = {}


def _init_worker(root, names, settings):
    torch.set_num_threads(1)
    index = {row["name"]: row for row in prepare(root)}
    _WORKER["samples"] = {name: load_sample(root, index[name], settings["invariant"], settings["vertex_chamfer"])
                          for name in names}
    _WORKER["net"] = WeightNet(feature_count(settings["invariant"]), settings["hidden"], settings["layers"])
    _WORKER["settings"] = settings


def _fitness(task):
    theta, names = task
    net = _WORKER["net"]
    vector_to_parameters(torch.as_tensor(theta), net.parameters())
    settings = _WORKER["settings"]
    scores = [relative(s, proxy(s, run_mesh(net, s, settings["method"], settings["prior"])))
              for s in (_WORKER["samples"][n] for n in names)]
    # The ratios of "select" go from 1 to more than 100, so the log stops a few meshes from deciding the score.
    return float(np.mean(np.log(scores)) if settings["log_fitness"] else np.mean(scores))


def train_es(codename, root, out, generations=400, population=32, sigma=0.05, lr=0.02, batch=8, hidden=16, layers=2,
             invariant=False, vertex_chamfer=False, eval_every=20, deadline_hours=None, workers=None, seed=0,
             final_names=None, method="meshlab", prior_name=None, log_fitness=False):
    """OpenAI-ES with antithetic pairs, rank shaping and Adam. The best tune score selects the parameters.

    batch=None uses all train meshes in each generation, so the score of a generation has less noise.
    method: "meshlab" (weighted QEM of MeshLab) or "select" (vertex clustering, no QEM).
    prior_name: "select" only; "lap-area" adds the rule of `prior` to the network output. log_fitness: mean of the log ratios.
    """
    start = time.time()
    out = Path(out) / codename
    out.mkdir(parents=True, exist_ok=True)
    index = prepare(root)
    tune = sorted(tune_names(index))
    train = sorted(r["name"] for r in index if r["split"] == "train" and r["name"] not in tune)
    settings = dict(invariant=invariant, hidden=hidden, layers=layers, vertex_chamfer=vertex_chamfer, method=method,
                    prior=prior_name, log_fitness=log_fitness)
    config = dict(codename=codename, generations=generations, population=population, sigma=sigma, lr=lr, batch=batch,
                  seed=seed, **settings)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WeightNet(feature_count(invariant), hidden, layers, zero_head=method == "meshlab" or prior_name is not None)
    theta = parameters_to_vector(net.parameters()).detach().numpy().astype(np.float64)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    half = population // 2
    history, best = [], (np.inf, theta.copy(), 0)
    workers = workers or multiprocessing.cpu_count()
    print(f"{codename}: {theta.size} parameters, {workers} workers", flush=True)
    with multiprocessing.get_context("spawn").Pool(workers, _init_worker, (root, train + tune, settings)) as pool:
        for generation in range(generations + 1):
            if generation % eval_every == 0 or generation == generations:
                tune_score = pool.map(_fitness, [(theta.astype(np.float32), [n]) for n in tune])
                score = float(np.mean(tune_score))
                history.append(dict(generation=generation, tune=score, minutes=(time.time() - start) / 60))
                if score < best[0]:
                    best = (score, theta.copy(), generation)
                print(f"{codename} gen {generation} tune {score:.4f} best {best[0]:.4f} ({history[-1]['minutes']:.1f} min)", flush=True)
            if generation == generations or (deadline_hours and time.time() - start > deadline_hours * 3600):
                break
            names = train if batch is None else list(rng.choice(train, batch, replace=False))
            eps = rng.standard_normal((half, theta.size))
            candidates = np.concatenate([theta + sigma * eps, theta - sigma * eps]).astype(np.float32)
            scores = np.array(pool.map(_fitness, [(c, names) for c in candidates]))
            ranks = np.empty(population)
            ranks[np.argsort(scores)] = np.linspace(-0.5, 0.5, population)
            grad = (ranks[:half] - ranks[half:]) @ eps / (half * sigma)  # gradient of the score: lower is better
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            step = generation + 1
            theta -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            history[-1]["train"] = float(scores.mean())

    vector_to_parameters(torch.as_tensor(best[1], dtype=torch.float32), net.parameters())
    torch.save(dict(config=config, state=net.state_dict(), generation=best[2], tune=best[0]), out / "model.pt")
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["generation", "tune", "train", "minutes"])
        writer.writeheader()
        writer.writerows(history)
    print(f"{codename}: best tune {best[0]:.4f} at generation {best[2]}", flush=True)
    return final_evaluation(out, root, names=final_names)


def load_net(run):
    saved = torch.load(Path(run) / "model.pt", weights_only=False)
    config = saved["config"]
    net = WeightNet(feature_count(config["invariant"]), config["hidden"], config["layers"])
    net.load_state_dict(saved["state"])
    return net, config


def final_evaluation(run, root, guard=True, names=None, out_name="final.csv"):
    """Task metrics on all meshes: MeshLab QEM without a network, and with the weights of the network.

    The guard is a step of the compression (it has the original): it keeps the output of the network only if
    neither the Chamfer distance nor the RMSE angle is worse than without the network. It costs 0 bytes,
    because the stored file is the output mesh itself. The method "select" has no guard: it must show the
    network without QEM.
    """
    net, config = load_net(run)
    method, prior_name = config.get("method", "meshlab"), config.get("prior")
    guard = guard and method == "meshlab"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for row in prepare(root):
            if names and row["name"] not in names:
                continue
            original_path = Path(root) / "meshes" / row["name"] / "original.ply"
            sample = load_sample(root, row, config["invariant"])
            scores = {}
            meshes = [("meshlab10", simplify(sample["original"], sample["target"])),
                      ("net10", run_mesh(net, sample, method, prior_name))]
            if prior_name:
                meshes.append(("rule10", cluster(sample["original"], sample["target"], prior(sample, prior_name))))
            for name, mesh in meshes:
                save_ply(mesh, Path(tmp) / f"{name}.ply")
                scores[name] = evaluate(original_path, Path(tmp) / f"{name}.ply")
            use_net = scores["net10"]["chamfer"] <= scores["meshlab10"]["chamfer"] and \
                scores["net10"]["rmse_angle_deg"] <= scores["meshlab10"]["rmse_angle_deg"]
            scores["net10-guard"] = scores["net10" if use_net or not guard else "meshlab10"]
            for name, values in scores.items():
                rows.append(dict(name=row["name"], split=row["split"], method=name, **values))
            print(row["name"], {k: round(s["chamfer"], 2) for k, s in scores.items()}, flush=True)
    with open(Path(run) / out_name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    import sys

    root = Path(__file__).parent / "data"
    train_es(sys.argv[1] if len(sys.argv) > 1 else "orig-smoke", root, Path(__file__).parent / "results" / "orig-smoke",
             generations=int(sys.argv[2]) if len(sys.argv) > 2 else 2, population=4, batch=2, eval_every=1,
             final_names={"sofa_0770", "table_0490"})

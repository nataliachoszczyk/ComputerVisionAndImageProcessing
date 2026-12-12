"""Training and evaluation of the encoder and decoder (mode "net"), and the direct optimization of each mesh (mode "opt")."""
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from data import load_ply, prepare, save_ply, save_stored, subdivide
from metrics import evaluate
from model import Encoder, MeshNet, edge_index, feature_count, spread_to_vertices, vertex_features

POOL = 30000  # surface points of the original for the loss and for the encoder
CONTEXT = 16  # nearest original points of each vertex for the encoder


def tune_names(index):
    """The 4th model of each class is the tune part: it selects the checkpoint. The other 30 train meshes train the network."""
    names, seen = set(), {}
    for row in index:
        if row["split"] == "train":
            seen[row["category"]] = seen.get(row["category"], 0) + 1
            if seen[row["category"]] == 4:
                names.add(row["name"])
    return names


def parents_of(coarse, fine):
    """The stored parents of each vertex of the fine mesh, with weights.

    An old vertex has itself as parent. A new vertex of the subdivision is the midpoint of a coarse edge,
    so it has the two ends of this edge as parents.
    """
    n_old = len(coarse.vertices)
    parents = np.repeat(np.arange(len(fine.vertices))[:, None], 2, axis=1)
    weights = np.full(parents.shape, 0.5)
    if len(fine.vertices) > n_old:
        edges = coarse.edges_unique
        midpoints = coarse.vertices[edges].mean(axis=1)
        _, edge = cKDTree(midpoints).query(fine.vertices[n_old:])
        parents[n_old:] = edges[edge]
    return parents, weights


def load_sample(root, row, variant, use_position, device):
    """The input mesh of one variant with its features, and points of the original surface for the loss and the encoder."""
    folder = Path(root) / "meshes" / row["name"]
    if variant == "a":
        coarse = load_ply(folder / "qem10.ply")
        stored_path, base, is_new = folder / "qem10.ply", coarse, None
    else:
        coarse = load_ply(folder / "qem025.ply")
        stored_path, base = folder / "qem025.ply", subdivide(coarse)
        is_new = np.arange(len(base.vertices)) >= len(coarse.vertices)
    parents, weights = parents_of(coarse, base)
    original = load_ply(folder / "original.ply")
    points, face_index = trimesh.sample.sample_surface(original, POOL, seed=0)
    normals = original.face_normals[face_index]
    _, near = cKDTree(points).query(base.vertices, CONTEXT)
    context = np.concatenate([points[near] - base.vertices[:, None], normals[near]], axis=2)
    as_tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    return dict(
        name=row["name"], original_path=folder / "original.ply", stored_path=stored_path, coarse=coarse,
        faces_np=base.faces, vertices=as_tensor(base.vertices), faces=as_tensor(base.faces, torch.long),
        features=vertex_features(base, is_new, use_position).to(device), edges=edge_index(base).to(device),
        points=as_tensor(points), normals=as_tensor(normals), context=as_tensor(context),
        parents=as_tensor(parents, torch.long), weights=as_tensor(weights), stored_count=len(coarse.vertices),
    )


def loss_terms(sample, displacement, samples, normal_loss="angle"):
    """Chamfer distance, normal error and smoothness, with points sampled on the current output surface.

    normal_loss "angle": the squared angle (radians) between the normal of each original point and the normal
    of the nearest output point, as in the RMSE angle of the task. "angle90": the same, but an angle above
    90 degrees does not count. Such angles come mostly from thin parts with two opposite walls, and a move
    of the vertices cannot correct them. "cos": 1 - cos in the two directions.
    """
    vertices = sample["vertices"] + displacement
    triangles = vertices[sample["faces"]]
    cross = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=1)
    area = cross.norm(dim=1)
    face_normals = cross / area.clamp(min=1e-12)[:, None]
    # The choice of the faces is not differentiable, but the positions on the faces are.
    face = torch.multinomial(area.detach() + 1e-12, samples, replacement=True)
    r = torch.rand(samples, 2, device=vertices.device)
    r = torch.where(r.sum(1, keepdim=True) > 1, 1 - r, r)
    t = triangles[face]
    points = t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0])
    normals = face_normals[face]
    pick = torch.randint(len(sample["points"]), (samples,), device=vertices.device)
    target, target_normals = sample["points"][pick], sample["normals"][pick]
    distance = torch.cdist(points, target) ** 2
    to_target, to_output = distance.min(dim=1), distance.min(dim=0)
    chamfer = to_target.values.mean() + to_output.values.mean()
    if normal_loss in ("angle", "angle90"):
        a, b = target_normals, normals[to_output.indices]
        # atan2 has a finite gradient at 0 and 180 degrees, acos does not.
        sine = torch.sqrt((torch.linalg.cross(a, b, dim=1) ** 2).sum(1) + 1e-8)
        angle = torch.atan2(sine, (a * b).sum(1))
        if normal_loss == "angle90":
            angle = angle * (angle < torch.pi / 2)
        normal = (angle ** 2).mean()
    else:
        normal = (1 - (normals * target_normals[to_target.indices]).sum(1)).mean() \
            + (1 - (target_normals * normals[to_output.indices]).sum(1)).mean()
    edges = sample["edges"]
    smooth = ((displacement[edges[0]] - displacement[edges[1]]) ** 2).sum(1).mean()
    return chamfer, normal, smooth


def rotate(sample, use_position, rng):
    """A copy of a sample with a random rotation of all positions and vectors (augmentation).

    The positions and the normals of the mesh then do not identify a train mesh.
    """
    rotation = torch.as_tensor(Rotation.random(random_state=rng).as_matrix(), dtype=torch.float32, device=sample["vertices"].device)
    out = dict(sample)
    out["vertices"] = sample["vertices"] @ rotation.T
    out["points"] = sample["points"] @ rotation.T
    out["normals"] = sample["normals"] @ rotation.T
    context = sample["context"]
    out["context"] = torch.cat([context[..., :3] @ rotation.T, context[..., 3:] @ rotation.T], dim=-1)
    # The vector features: position (optional), vertex normal, vector to the mean of the neighbours.
    vectors = 3 if use_position else 2
    features = sample["features"].clone()
    for k in range(vectors):
        features[:, 3 * k:3 * k + 3] = features[:, 3 * k:3 * k + 3] @ rotation.T
    out["features"] = features
    return out


def score(sample, displacement, code, folder):
    """Save the output mesh (and the stored file with the codes), and compute the metrics of the task."""
    path = Path(folder) / f"{sample['name']}.ply"
    vertices = (sample["vertices"] + displacement).detach().cpu().numpy()
    save_ply(trimesh.Trimesh(vertices, sample["faces_np"], process=False), path)
    stored = sample["stored_path"]
    if code is not None:
        stored = Path(folder) / f"{sample['name']}.stored.ply"
        save_stored(sample["coarse"], np.round(code.detach().cpu().numpy() * 127).astype(np.int8), stored)
    return evaluate(sample["original_path"], path, stored)


def relative(scores, baseline):
    """Chamfer and RMSE angle, each divided by the value without a network, as means over the meshes. Below 1 is better.

    The selection score is the mean of the two values.
    """
    chamfer = np.mean([s["chamfer"] / max(b["chamfer"], 1e-12) for s, b in zip(scores, baseline)])
    angle = np.mean([s["rmse_angle_deg"] / max(b["rmse_angle_deg"], 1e-12) for s, b in zip(scores, baseline)])
    return float((chamfer + angle) / 2), float(chamfer), float(angle)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(codename, root, out, device="cpu", variant="b", mode="net", code_size=2, use_position=True,
                   layers=3, hidden=64, max_step=0.1, normal_loss="angle", w_normal=0.05, w_smooth=1.0, augment=False, steps=20000,
                   batch=4, samples=4096, lr=1e-3, eval_every=1000, opt_steps=2000, seed=0, deadline_hours=None,
                   names=None):
    """Train (or optimize), select the best checkpoint on the tune meshes, and score all meshes.

    code_size 0 gives only the decoder (no stored codes).
    Writes out/<codename>/: config.json, history.csv, results.csv, model.pt and the output meshes.
    `names` limits the meshes, for a smoke test.
    """
    config = {k: v for k, v in locals().items() if k not in ("root", "out")}
    start = time.time()
    torch.manual_seed(seed)
    out = Path(out) / codename
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    index = [row for row in prepare(root) if names is None or row["name"] in names]
    tune = tune_names(prepare(root))
    split = {row["name"]: "tune" if row["name"] in tune else row["split"] for row in index}
    samples_by_split = {}
    for row in index:
        samples_by_split.setdefault(split[row["name"]], []).append(load_sample(root, row, variant, use_position, device))
    train, tune_set = samples_by_split.get("train", []), samples_by_split.get("tune", [])
    print(f"{codename}: {len(train)} train, {len(tune_set)} tune, data {time.time() - start:.0f} s", flush=True)
    weigh = lambda terms: terms[0] + w_normal * terms[1] + w_smooth * terms[2]
    history = []

    if mode == "opt":
        # No network: each mesh gets its own displacement, optimized against its original (an upper bound).
        displacements = {}
        samples_by_split.pop("train", None)  # the upper bound is necessary only for the tune and test meshes
        for sample in [s for part in samples_by_split.values() for s in part]:
            displacement = torch.zeros_like(sample["vertices"], requires_grad=True)
            optimizer = torch.optim.Adam([displacement], lr=lr)
            for _ in range(opt_steps):
                optimizer.zero_grad()
                weigh(loss_terms(sample, displacement, samples, normal_loss)).backward()
                optimizer.step()
            displacements[sample["name"]] = displacement.detach()
        predict = lambda sample: (displacements[sample["name"]], None)
    else:
        decoder = MeshNet(feature_count(use_position) + code_size, hidden, layers, max_step).to(device)
        encoder = Encoder(feature_count(use_position), code_size, hidden).to(device) if code_size else None
        modules = torch.nn.ModuleList([m for m in (decoder, encoder) if m is not None])
        optimizer = torch.optim.AdamW(modules.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        def predict(sample):
            features, code = sample["features"], None
            if encoder is not None:
                code = encoder(features, sample["context"], sample["edges"], sample["parents"], sample["weights"],
                               sample["stored_count"])
                features = torch.cat([features, spread_to_vertices(code, sample["parents"], sample["weights"])], dim=1)
            return decoder(features, sample["edges"]), code

        tmp = out / "tmp"
        tmp.mkdir(exist_ok=True)
        zero = lambda sample: torch.zeros_like(sample["vertices"])
        baseline = [score(s, zero(s), None, tmp) for s in tune_set]
        # A few train meshes show if the network fits the train data in the real metrics.
        watch = train[:5]
        watch_baseline = [score(s, zero(s), None, tmp) for s in watch]
        best, best_state = 1.0, copy.deepcopy(modules.state_dict())
        running = np.zeros(3)
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            rng = np.random.default_rng(seed + step)
            for i in rng.choice(len(train), batch):
                sample = rotate(train[i], use_position, rng) if augment else train[i]
                terms = loss_terms(sample, predict(sample)[0], samples, normal_loss)
                (weigh(terms) / batch).backward()
                running += [t.item() / batch for t in terms]
            optimizer.step()
            scheduler.step()
            late = deadline_hours and time.time() - start > deadline_hours * 3600
            if step % eval_every == 0 or step == steps or late:
                with torch.no_grad():
                    tune_scores = [score(s, *predict(s), tmp) for s in tune_set]
                    tune_score, tune_chamfer, tune_angle = relative(tune_scores, baseline) if tune_set else (1.0, 1.0, 1.0)
                    _, train_chamfer, train_angle = relative([score(s, *predict(s), tmp) for s in watch], watch_baseline)
                chamfer, normal, smooth = running / eval_every
                history.append(dict(step=step, chamfer=chamfer, normal=normal, smooth=smooth, tune=tune_score,
                                    tune_chamfer=tune_chamfer, tune_angle=tune_angle, train_chamfer=train_chamfer,
                                    train_angle=train_angle, minutes=(time.time() - start) / 60))
                print(history[-1], flush=True)
                running[:] = 0
                if tune_score < best:
                    best, best_state = tune_score, copy.deepcopy(modules.state_dict())
            if late:
                print("deadline", flush=True)
                break
        modules.load_state_dict(best_state)
        torch.save(best_state, out / "model.pt")
        write_csv(history or [dict(step=0)], out / "history.csv")

    rows = []
    with torch.no_grad():
        for part, part_samples in samples_by_split.items():
            for sample in part_samples:
                rows.append(dict(name=sample["name"], split=part, method=codename, **score(sample, *predict(sample), out / "meshes")))
    write_csv(rows, out / "results.csv")
    print(f"{codename}: done in {(time.time() - start) / 60:.1f} min", flush=True)
    return rows

"""Vertex features, the decoder network that moves the vertices, and the encoder network that makes the stored codes."""
import numpy as np
import torch
from torch import nn


def edge_index(mesh):
    """Mesh edges in the two directions, shape (2, 2E)."""
    e = mesh.edges_unique
    return torch.as_tensor(np.concatenate([e, e[:, ::-1]]).T.copy(), dtype=torch.long)


def vertex_features(mesh, is_new=None, use_position=True):
    """Decoder features of each vertex, computed only from the stored mesh (the decompression has no original).

    position (3, optional), vertex normal (3), vector to the mean of the neighbours (3),
    mean edge length (1), spread of the adjacent face normals (1), log degree (1), is_new flag (1).
    """
    v, f = mesh.vertices, mesh.faces
    n = len(v)
    e = mesh.edges_unique
    degree = np.bincount(e.ravel(), minlength=n).astype(float)
    neighbour_sum = np.zeros((n, 3))
    np.add.at(neighbour_sum, e[:, 0], v[e[:, 1]])
    np.add.at(neighbour_sum, e[:, 1], v[e[:, 0]])
    laplacian = neighbour_sum / np.maximum(degree, 1)[:, None] - v
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    length_sum = np.bincount(e[:, 0], length, n) + np.bincount(e[:, 1], length, n)
    mean_length = length_sum / np.maximum(degree, 1)
    normals = mesh.vertex_normals
    # 1 - cos between the vertex normal and each adjacent face normal: 0 on a flat area, large at a sharp edge.
    spread = np.zeros(n)
    count = np.zeros(n)
    for k in range(3):
        np.add.at(spread, f[:, k], 1 - np.sum(normals[f[:, k]] * mesh.face_normals, axis=1))
        np.add.at(count, f[:, k], 1)
    spread /= np.maximum(count, 1)
    new = np.zeros(n) if is_new is None else is_new.astype(float)
    parts = [normals, laplacian, mean_length[:, None], spread[:, None], np.log1p(degree)[:, None], new[:, None]]
    if use_position:
        parts.insert(0, v)
    return torch.as_tensor(np.concatenate(parts, axis=1), dtype=torch.float32)


def feature_count(use_position=True):
    return 10 + (3 if use_position else 0)


def neighbour_mean(h, edges):
    out = torch.zeros_like(h).index_add_(0, edges[0], h[edges[1]])
    count = torch.zeros(len(h), 1, device=h.device).index_add_(0, edges[0], torch.ones(edges.shape[1], 1, device=h.device))
    return out / count.clamp(min=1)


class Layer(nn.Module):
    """One message passing step: the vertex state and the mean state of its neighbours go through an MLP."""

    def __init__(self, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, h, edges):
        return h + self.mlp(torch.cat([h, neighbour_mean(h, edges)], dim=1))


def quantize(code):
    """8-bit quantization of a code in [-1, 1]. The gradient passes through the rounding (straight-through)."""
    return code + (torch.round(code * 127) / 127 - code).detach()


def pool_to_stored(h, parents, weights, stored_count):
    """Weighted mean of the vertex states into the stored vertices (the parents of each vertex)."""
    out = torch.zeros(stored_count, h.shape[1], device=h.device)
    total = torch.zeros(stored_count, 1, device=h.device)
    for k in range(parents.shape[1]):
        out.index_add_(0, parents[:, k], h * weights[:, k:k + 1])
        total.index_add_(0, parents[:, k], weights[:, k:k + 1])
    return out / total.clamp(min=1e-12)


def spread_to_vertices(code, parents, weights):
    """The code of each vertex: the weighted mean of the codes of its stored parents."""
    return sum(code[parents[:, k]] * weights[:, k:k + 1] for k in range(parents.shape[1]))


class Encoder(nn.Module):
    """Sees the original near each vertex and gives a quantized code for each stored vertex.

    context: (n, k, 6) offsets and normals of the k nearest original points of each vertex.
    """

    def __init__(self, in_features, code_size, hidden=64, layers=2):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(6, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.vertex = nn.Sequential(nn.Linear(in_features + hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, code_size)

    def forward(self, features, context, edges, parents, weights, stored_count):
        local = self.points(context).max(dim=1).values
        h = self.vertex(torch.cat([features, local], dim=1))
        for layer in self.layers:
            h = layer(h, edges)
        return quantize(torch.tanh(self.head(pool_to_stored(h, parents, weights, stored_count))))


class MeshNet(nn.Module):
    """Gives the displacement of each vertex. After `layers` steps, a vertex sees the vertices up to `layers` edges away."""

    def __init__(self, in_features, hidden=64, layers=3, max_step=0.1):
        super().__init__()
        self.max_step = max_step
        self.encoder = nn.Sequential(nn.Linear(in_features, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, 3)
        # The start is the identity: the output mesh is the QEM mesh.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, edges):
        h = self.encoder(features)
        for layer in self.layers:
            h = layer(h, edges)
        return self.max_step * torch.tanh(self.head(h))

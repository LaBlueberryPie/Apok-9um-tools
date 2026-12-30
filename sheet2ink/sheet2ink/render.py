"""The layers of one block of a mesh, sampled from the scan on the graphics card (trilinear, one voxel apart)."""
import numpy as np
import torch

from .scan import CHUNK


def grids(mesh, y, x, device):
    """place and normal of every pixel of the block at (y, x), bilinear between nodes, and which are on the sheet"""
    r, c, h, w = mesh.window(y, x)
    node = np.s_[r.start:r.stop + 1, c.start:c.stop + 1]
    ok = mesh.ok[node][..., None]
    p = torch.from_numpy(np.where(ok, mesh.grid[node], 0)).to(device)
    n = torch.from_numpy(np.where(ok, mesh.normal[node], 0)).to(device)
    u = (torch.arange(y, y + h, device=device, dtype=torch.float64) + .5) / mesh.cell[0]
    v = (torch.arange(x, x + w, device=device, dtype=torch.float64) + .5) / mesh.cell[1]
    i, j = torch.floor(u).long(), torch.floor(v).long()
    fy, fx = (u - i).float()[:, None, None], (v - j).float()[None, :, None]
    inside = (i < mesh.quad.shape[0])[:, None] & (j < mesh.quad.shape[1])[None]
    i, j = i.clamp(max=mesh.quad.shape[0] - 1) - r.start, j.clamp(max=mesh.quad.shape[1] - 1) - c.start
    quad = torch.from_numpy(mesh.quad[r, c].copy()).to(device)
    inside &= quad[i][:, j]

    def between(a):
        return (a[i][:, j] * (1 - fy) * (1 - fx) + a[i][:, j + 1] * (1 - fy) * fx
                + a[i + 1][:, j] * fy * (1 - fx) + a[i + 1][:, j + 1] * fy * fx)
    p, n = between(p), between(n)
    return p, n / (n.norm(dim=-1, keepdim=True) + 1e-9), inside


def render(mesh, y, x, keys, chunks, layers, device):
    """uint8 (layers, h, w), middle layer on the mesh, index growing along the mesh's normal; and the mask (h, w).
    keys: n x 3 chunk numbers (z, y, x); chunks: uint8 (n + 1, 64, 64, 64), number 0 empty"""
    p, n, inside = grids(mesh, y, x, device)
    out = torch.zeros((layers,) + inside.shape, dtype=torch.uint8, device=device)
    if not len(keys) or not inside.any():
        return out, inside
    keys = torch.as_tensor(keys, device=device)
    low = keys.min(0).values - 1
    table = torch.zeros(tuple((keys.max(0).values - low + 2).tolist()), dtype=torch.long, device=device)
    table[tuple((keys - low).unbind(1))] = torch.arange(1, len(keys) + 1, device=device)
    last = torch.tensor(table.shape, device=device) - 1
    voxels = torch.from_numpy(chunks).to(device).reshape(-1)

    def at(z, y, x):
        a, b, c = [(t // CHUNK - low[m]).clamp(min=0).minimum(last[m]) for m, t in enumerate((z, y, x))]
        return voxels[((table[a, b, c] * CHUNK + z % CHUNK) * CHUNK + y % CHUNK) * CHUNK + x % CHUNK].float()
    p, n = p[inside], n[inside]
    for k in range(layers):
        s = p + (k - (layers - 1) / 2) * n
        f = torch.floor(s)
        r, (x0, y0, z0) = s - f, f.long().unbind(1)
        a = 0
        for corner in range(8):
            dz, dy, dx = corner >> 2, (corner >> 1) & 1, corner & 1
            w = [r[:, m] if d else 1 - r[:, m] for m, d in ((2, dz), (1, dy), (0, dx))]
            a = a + w[0] * w[1] * w[2] * at(z0 + dz, y0 + dy, x0 + dx)
        out[k][inside] = a.round().clamp(0, 255).to(torch.uint8)
    return out, inside

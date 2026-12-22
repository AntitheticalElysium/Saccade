"""Where a frame's cells are in the world. A frame's geometry is one vector (SIZE), carried where the grid world carried its
position: VIEW, the 3 x 4 matrix taking a world point to (column w, row w, w) in screen cells; POINT, each cell's world point
and its distance from the camera; EYE, the camera's place; MOTION, the sensed displacement into the frame, in the body's own axes. A top-down grid
world is the case w = 1 (`grid`), a camera with a depth sensor the general one (`camera`)."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

GRID, N = 9, 81
MOTION = 3                                                               # forward, left, turn to the left (metres, radians)
SIZE = 12 + 4 * N + 3 + MOTION
PAIR = 10                                                                # what two views of a place say of each other (terms)
NEAR = 0.05                                                              # a point nearer the camera plane is behind it


def view(g: Tensor) -> Tensor:
    return g[..., :12].unflatten(-1, (3, 4))


def point(g: Tensor) -> Tensor:
    return g[..., 12:12 + 4 * N].unflatten(-1, (N, 4))


def eye(g: Tensor) -> Tensor:
    return g[..., 12 + 4 * N:15 + 4 * N]


def motion(g: Tensor) -> Tensor:
    return g[..., -MOTION:]


def project(v: Tensor, x: Tensor):
    """World points x [..., 3] in views v [..., 3, 4] -> (column, row) in cells [..., 2], and w [...]."""
    u = (v[..., :3] * x[..., None, :]).sum(-1) + v[..., 3]
    w = u[..., 2]
    return u[..., :2] / w.clamp(min=NEAR)[..., None], w


def terms(x: Tensor, w: Tensor, off: Tensor, now: Tensor, then: Tensor) -> Tensor:
    """A stored cell's point and distance x [n, 4] as this frame sees it: w [n] how far, off [n, 2] its place in the asking
    cell from the centre; now, then [n, 3] where the two cameras stand -> [n, PAIR]: log distance, its square, log (distance
    then / now), its square, offset squared, their product, the cosine of the angle between the two directions, on which side
    it opens, and the offset's column and row. Nothing here depends on the world's origin or its north."""
    depth, near = w.log(), (x[:, 3] / w).log()
    a, b = F.normalize(x[:, :3] - now, dim=-1), F.normalize(x[:, :3] - then, dim=-1)
    return torch.stack([depth, depth.square(), near, near.square(), off.square().sum(-1), near * depth, (a * b).sum(-1),
                        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], off[:, 0], off[:, 1]], -1)


def camera(position, rotation, distance, focal, centre, cell):
    """MuJoCo's camera (x right, y up, looking along -z): position [T, 3], rotation [T, 3, 3] (its axes in the world), distance
    [T, 81] along the optical axis at each cell's centre pixel, focal length and principal point in pixels, cell size in
    pixels -> geometry [T, SIZE], float32."""
    T, R = len(position), rotation.astype(np.float64)
    px = (cell * np.arange(GRID) + cell // 2 + 0.5 - centre) / focal
    ray = np.stack([np.tile(px, GRID), -np.repeat(px, GRID), -np.ones(N)], 1)
    x = position[:, None] + np.einsum("tij,cj,tc->tci", R, ray, distance)
    K = np.array([[focal, 0, -centre], [0, -focal, -centre], [0, 0, -cell]]) / cell
    Rt = R.transpose(0, 2, 1)
    v = K @ np.concatenate([Rt, -Rt @ position[:, :, None]], 2)
    ahead = -R[:, :2, 2] / np.linalg.norm(R[:, :2, 2], axis=1, keepdims=True)
    step, turn = np.diff(position[:, :2], axis=0), np.arctan2(ahead[:, 1], ahead[:, 0])
    a = ahead[:-1]
    m = np.stack([(step * a).sum(1), a[:, 0] * step[:, 1] - a[:, 1] * step[:, 0], (np.diff(turn) + math.pi) % (2 * math.pi) - math.pi], 1)
    return np.concatenate([v.reshape(T, 12), np.concatenate([x, distance[..., None]], 2).reshape(T, -1), position,
                           np.concatenate([np.zeros((1, MOTION)), m])], 1).astype(np.float32)


def grid(position):
    """Craftax's top-down view: position [T, 2] (row, column), the player at row 3, column 4; one cell is one unit."""
    T, r, c = len(position), *np.divmod(np.arange(N), GRID)
    v = np.zeros((T, 3, 4))
    v[:, 0, 1], v[:, 0, 3], v[:, 1, 0], v[:, 1, 3], v[:, 2, 3] = 1, 4.5 - position[:, 1], 1, 3.5 - position[:, 0], 1
    x = np.stack([position[:, :1] + r - 3, position[:, 1:] + c - 4, np.zeros((T, N)), np.ones((T, N))], 2)
    m = np.zeros((T, MOTION))
    m[1:, :2] = np.diff(position, axis=0)
    far = np.concatenate([position, np.full((T, 1), 1e6)], 1)            # seen from straight above: one direction for all
    return np.concatenate([v.reshape(T, 12), x.reshape(T, -1), far, m], 1).astype(np.float32)

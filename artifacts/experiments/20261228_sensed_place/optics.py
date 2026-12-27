"""Camera geometry in body coordinates. Focal length and fixed extrinsics are sensor calibration.
The motion is (forward, left, left turn) into the later image in the earlier body's axes.
"""

import math
import torch
import torch.nn.functional as F

FOCAL = 32 / math.tan(math.radians(40))
CENTER = 32.0
PITCH = math.atan(0.1)
C, S = math.cos(PITCH), math.sin(PITCH)


def pixels(n, device):
    if n == 27:
        i = torch.arange(n, device=device)
        return (i // 3) * 7 + (i % 3) * 2 + 1.5
    if n == 9:
        return torch.arange(n, device=device) * 7 + 3.5
    assert n == 63
    return torch.arange(n, device=device) + 0.5


def pixel_location(z, n):
    if n == 27:
        # Inverse of the three overlapping adaptive-pool samples per cell.
        cell = torch.floor((z - 1.5) / 7)
        a = z - 1.5 - 7 * cell
        return 3 * cell + a * 0.5 - torch.relu(a - 4) / 6
    return (z - 0.5) if n == 63 else (z - 3.5) / 7


def rays(n, device):
    w = (pixels(n, device) - CENTER) / FOCAL
    v, u = torch.meshgrid(w, w, indexing="ij")
    return torch.stack([C - S * v, -u, -S - C * v], 0)


def rot(xy, a):
    x, y = xy.unbind(-1)
    c, s = a.cos(), a.sin()
    return torch.stack([c * x - s * y, s * x + c * y], -1)


def inverse(u):
    return torch.cat([-rot(u[..., :2], -u[..., 2]), -u[..., 2:]], -1)


def compose(u, v):
    return torch.cat([u[..., :2] + rot(v[..., :2], u[..., 2]), u[..., 2:] + v[..., 2:]], -1)


def integrate(steps, origin=None):
    """Each row is a displacement into a frame. No normalization or access to a future."""
    if origin is None:
        origin = torch.zeros_like(steps[..., 0, :])
    angle = origin[..., 2:] + steps[..., 2].cumsum(-1)
    pos = rot(steps[..., :2], angle - steps[..., 2]).cumsum(-2) + origin[..., None, :2]
    return torch.cat([pos, angle.unsqueeze(-1)], -1)


def grid(depth, step, n=None):
    """For each target cell, where in a source view does it land?
    step expresses the target camera in the source frame. No source depth required.
    """
    if n is None:
        n = depth.shape[-1]
    xf, xl, xu = rays(depth.shape[-1], depth.device).unbind(0)
    d = depth
    f, lateral, th = step.float().reshape(-1, 3, 1, 1).unbind(1)
    ca, sa = th.cos(), th.sin()
    Fwd = (ca * xf - sa * xl) * d + f
    Left = (sa * xf + ca * xl) * d + lateral
    Up = xu * d
    z = C * Fwd - S * Up
    a = FOCAL / z.clamp(min=1.0e-5)
    xp, yp = CENTER - a * Left, CENTER - a * (S * Fwd + C * Up)
    gx, gy = pixel_location(xp, n), pixel_location(yp, n)
    uv = torch.stack([gx, gy], -1) * (2.0 / (n - 1)) - 1.0
    return uv, z


def warp(im, depth, step):
    uv, z = grid(depth, step, im.shape[-1])
    valid = (z > 0.005) & (uv[..., 0].abs() <= 1.0) & (uv[..., 1].abs() <= 1.0)
    sampled = F.grid_sample(im, uv, padding_mode="border", align_corners=True)
    return sampled, valid


def pack(pose, d, step, view=None):
    """Build the maze interface. The camera for a query can differ from its filing pose.
    The current camera matrix has no surface depths in it.
    """
    xyz = pose
    if view is None:
        view = pose
    a = view[..., 2]
    point = torch.zeros_like(a)
    r = torch.stack([a.sin(), -a.cos(), point], -1)
    up = torch.stack([S * a.cos(), S * a.sin(), C + point], -1)
    f = torch.stack([C * a.cos(), C * a.sin(), point - S], -1)
    mat = torch.stack([(r * FOCAL + CENTER * f) / 7, (-up * FOCAL + CENTER * f) / 7, f], -2)
    eye = F.pad(view[..., :2], (0, 1))
    mat = torch.cat([mat, -(mat * eye[..., None, :]).sum(-1, keepdim=True)], -1)
    local = rays(9, d.device).reshape(3, -1).T * d[..., None]
    pt = torch.cat(
        [rot(local[..., :2], xyz[..., None, 2]) + xyz[..., None, :2], local[..., 2:], d[..., None]], -1
    )
    return torch.cat([mat.flatten(-2), pt.flatten(-2), eye, step], -1)

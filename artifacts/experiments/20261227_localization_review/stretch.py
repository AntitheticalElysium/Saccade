"""Estimate whether actual frozen G1 tells a drifting pose which way to move.
This is an alignment intervention. No simulated pose variable is optimized.
"""

from pathlib import Path
import time
import sys
import itertools
import copy
import numpy as np

H = Path(__file__).resolve().parent
G = H.parent / "20261225_grown_together"
sys.path[:0] = [str(G / "arm/maze"), str(G)]
import torch  # noqa: E402
from saccade import model as M, train as TR, data as D  # noqa: E402
import judge as J  # noqa: E402

assert J.M is M and J.MAZE
DEV = J.DEV
P = 8
GAMES = list(range(25, 48, 2)) + list(range(49, 94, 4))
YAW = np.deg2rad(20.0)
FILE = H.parents[1] / "saccade_asking_maze/p1_world1/ckpt_04.pt"


def intervention(st, limit, axis, errors):
    # The agent's block and its eight prefix frames are fixed in their
    # own reference frame. Apply a rigid change of frame to prior evidence.
    tmp = copy.copy(st)
    tmp.point = st.point.clone()
    tmp.eye = st.eye.clone()
    if errors is None:
        tmp.world = st.world.clone()
        tmp.world[:, :limit] = -1
        return tmp
    a, b, rad = errors
    c, s = float(np.cos(rad * YAW)), float(np.sin(rad * YAW))
    rot = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float, device=DEV)
    shift = torch.tensor([a, b, 0.0], device=DEV, dtype=torch.float32)

    def transform(t):
        if rad == 0:
            return t + shift
        return (t - axis) @ rot.T + axis + shift

    tmp.point[:, :limit, :, :3] = transform(st.point[:, :limit, :, :3])
    tmp.eye[:, :limit] = transform(st.eye[:, :limit])
    return tmp


def episode(m, cfg, i):
    g, j = map(int, np.load(J.PANEL)["mazes"][i])
    ep = D.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    w, st = J.life(m, cfg, [ep], [0, g, j])
    assert st.t >= 1001 + P
    return w, st, int(D.episode_fields(ep)["size"])


def one(m, w, st, cfg, n, t, radius, check=False):
    den = m.denoiser
    c = w["c"]
    sc = cfg["shortcut"]
    k = sc["k_max"]
    stop = t + 64 + P
    sl = slice(t - P, t + 64)
    x = tuple(q[:, sl].float() for q in w["P"].parts())
    memo = m.belief.memory(w["before"][:, sl]), w["record"][:, sl].to(DEV)
    nsteps = P + 64
    row = torch.arange(t, stop, device=DEV)[None]
    boot = torch.zeros(1, dtype=torch.bool, device=DEV)
    rng = torch.Generator(DEV).manual_seed(7591 * n + t)
    levels = [M.shortcut_levels((1, nsteps), k, boot, DEV, rng) for _ in range(2)]
    noise = tuple(torch.randn(q.shape, device=DEV, generator=rng) for q in x)
    params = np.random.default_rng([6172, n, t])
    az = params.uniform(-np.pi, np.pi)
    offset = radius * np.array([np.cos(az), np.sin(az), params.choice([-1, 1])])
    slots = {}

    def score(error, full=False, s=None):
        shifted = intervention(st, t, st.eye[0, t + P], error) if s is None else s
        run = M.PlaceRun(
            den.place,
            shifted,
            torch.zeros_like(row),
            row,
            c["position"][:, sl],
            c["world"][:, sl],
            c["episode"][:, sl],
            stop,
        )
        capture = []
        if full:

            def peek(_, args, out):
                capture.append(out[0].detach().float())

            handle = den.register_forward_hook(peek)
        try:
            value = M.shortcut_loss(
                den,
                x,
                c["prev_action"][:, sl],
                memo,
                c["fixation"][:, sl],
                c["episode"][:, sl],
                c["valid"][:, sl],
                c["position"][:, sl],
                sc,
                boot,
                False,
                levels=levels,
                noise=noise,
                place=run,
            )[0, P:].float()
        finally:
            if full:
                handle.remove()
        assert value.shape == (64,) and torch.isfinite(value).all()
        return (
            torch.stack([value, (capture[0][0, P:] - x[0][0, P:]).square().mean((-1, -2))]) if full else value
        )

    slots["target"] = score(np.zeros(3), True)
    slots["removed"] = score(None, True)
    if check:
        tested = score(None, True, st)
        torch.testing.assert_close(tested, slots["target"], atol=0, rtol=0)
        # A moved future cannot change a past loss.
        z = copy.copy(st)
        z.point = st.point.clone()
        z.point[:, t + P + 48 :, :, :3] += 1
        other = score(None, True, z)
        torch.testing.assert_close(other[:, :48], slots["target"][:, :48], atol=0, rtol=0)
        assert (other[:, 54:] - tested[:, 54:]).abs().max() > 0
    for dimension in (2, 3):
        v = offset.copy()
        if dimension == 2:
            v[-1] = 0.0
        dirs = np.array(list(itertools.product([-1.0, 1.0], repeat=dimension)))
        tag = f"d{dimension}_"
        slots[tag + "offset"] = v[:dimension]
        slots[tag + "off"] = score(v, True)
        slots[tag + "half"] = score(0.5 * v, True)
        slots[tag + "draw"] = params.integers(0, len(dirs), 16)
        for cm in [5, 10, 20] if dimension == 2 else [10]:
            dr = np.pad(dirs, ((0, 0), (0, 3 - dimension)))
            test = torch.stack([score(v + cm * 0.01 * direction, True) for direction in dr])
            slots[tag + str(cm)] = test
    return {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in slots.items()}


@torch.no_grad()
def run(fixture=False):
    torch.cuda.set_per_process_memory_fraction(0.80)
    TR.pin_kernels()
    ck = torch.load(FILE, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    m = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    print("loaded", FILE, cfg["shortcut"], flush=True)
    targets = [0] if fixture else GAMES
    tic = time.monotonic()
    with TR.autocast(DEV, cfg):
        for i in targets:
            path = H / "run" / f"slope{i:02d}.npz"
            if path.exists():
                continue
            w, st, size = episode(m, cfg, i)
            radii = np.random.default_rng([1330, i]).permutation([0.25, 0.5, 1.0])
            cases = [
                one(m, w, st, cfg, i, t, radius, check=fixture or i == GAMES[0] and t == 256)
                for t, radius in zip((256, 512, 768), radii)
            ]
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f,
                    **{k: np.stack([a[k] for a in cases]) for k in cases[0]},
                    radius=radii,
                    size=size,
                    idx=i,
                )
            path.with_suffix(".tmp").replace(path)
            print(
                i,
                size,
                "elapsed",
                round(time.monotonic() - tic, 1),
                "GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                flush=True,
            )
            del w, st
            D.shard.cache_clear()


if __name__ == "__main__":
    run("test" in sys.argv)

"""Phase-matched sketches with and without external evidence, and controls for path shortcuts."""

from native import *
import decode as P
from survey import turn
import inside, copy, inspect

DIR = OUT / "prior"


@torch.no_grad()
def run(groups):
    DIR.mkdir(exist_ok=True)
    net, cfg, meta = network(2)
    torch.manual_seed(1)
    initial = M.M0(cfg).requires_grad_(False).eval()
    clock = time.monotonic()

    def prep(n):
        cpu, _, _, reset, values, project = inside.instrument(n)
        # The closures share dictionaries, not tensors of future observations.
        memory = inspect.getclosurevars(values).nonlocals["history"]
        return cpu, reset, memory

    mechanisms = [prep(m) for m in [net, initial]]
    for g in groups:
        for j in range(24):
            dst = DIR / f"{g}-{j}.npz"
            if dst.exists():
                continue
            with np.load(OUT / f"native2/{g}-{j}.npz") as z:
                c = {k: torch.from_numpy(z[k])[None] for k in ("first", "action", "reward", "felt")}
                c["terminated"] = torch.zeros_like(c["first"])
                emb = torch.from_numpy(z["emb"])[None].float()
                without = z["without"]
            src = pack(net, c, emb)
            out = {}
            # Neither arm has the external archive. Both see the same learned sensory tokens.
            for tag, m, (formula, clear, watched) in zip(["denied", "fresh"], [net, initial], mechanisms):
                core = m.belief
                clear()
                with patch.object(M.FunctionalMamba3, "forward", formula):
                    y, _ = core(
                        src,
                        core.initial(1, "cpu"),
                        c["first"].long().cumsum(1).repeat_interleave(2, 1),
                        fresh=c["first"],
                    )
                z = torch.cat([torch.cat([q[0] for q in v]) for v in watched.values()], -1)
                if tag == "denied":
                    err = np.linalg.norm(y[0, ::2][PICK].numpy() - without) / np.linalg.norm(without)
                    assert err < 0.005, err
                    out["error"] = np.array(err)
                assert z.shape == (125, 1152)
                out[tag] = z.numpy()
            with dst.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **out)
            dst.with_suffix(".tmp").replace(dst)
            if j % 6 == 5:
                print(g, j, round(time.monotonic() - clock, 1), flush=True)


def path(g, j, z):
    x = z["motion"].astype(np.float64)
    angle = np.cumsum(x[:, 2])
    center = np.cumsum(turn(angle - x[:, 2], x[:, :2]), axis=0)
    delays = np.r_[1:17, 18:65:2, 72:257:8, 288:993:64]
    sample = PICK[:, None] - delays
    q = sample.clip(min=0)
    xy = turn(-angle[PICK, None], center[q] - center[PICK, None])
    yaw = angle[q] - angle[PICK, None]
    ph = z["felt"][q, 3:]
    r = np.cumsum(z["reward"])[PICK, None] - np.cumsum(z["reward"])[q]
    return np.concatenate([xy, np.stack([np.cos(yaw), np.sin(yaw), r, sample >= 0], -1), ph], -1).reshape(
        len(PICK), -1
    )


Pmat = np.random.default_rng(214).normal(size=(1152, 256)).astype("float32") / np.sqrt(1152)


def read(arm, g, j, z):
    if arm == "path":
        return path(g, j, z)
    if arm == "narrow":
        return np.load(OUT / f"inner2/{g}-{j}.npz")["sketch"] @ Pmat
    return np.load(DIR / f"{g}-{j}.npz")[arm]


if __name__ == "__main__":
    import inspect

    if sys.argv[1] == "collect":
        run(P.GROUPS if len(sys.argv) == 2 else [10])
    else:
        P.run(2, sys.argv[1:], extra=read)

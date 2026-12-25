"""Do the prospective place read and reinforcement history use compatible content codes?"""

from .core import torch, np, sys, world, load, save, log, guard, cat, time, exists, SEEDS
from . import associate, episodes
import torch.nn.functional as F


@torch.no_grad()
def prior():
    m, _, _ = world("cpu")
    tic = time.monotonic()
    for kind, count in [("education", 896), ("hidden_game", 256)]:
        for i in range(0, count, 4):
            key = f"prior_{kind}_{i:04d}"
            if exists(key):
                continue
            guard()
            x = load(f"{kind}_{i:04d}")
            frames = torch.tensor(x["images"])
            p = torch.cat([m.perception.periphery(v)[0] for v in frames.flatten(0, 1).split(192)])
            p = p.view(*frames.shape[:2], 81, 16)
            save(key, sensory=p.half().numpy(), command=x["past"], pay=x["pay"], ep=x["ep"])
            if i % 128 == 0:
                log(kind, i, round(time.monotonic() - tic, 1))


def binding(s, random):
    torch.manual_seed(s + 762)
    return associate.Bind("store").eval() if random else associate.get("store", s)


@torch.no_grad()
def query(kind, count, schedule):
    tag = "played" if kind == "education" else "hidden_stim_"
    x = cat([load(f"{tag}{i:04d}") for i in range(0, count, 4)])
    a = load("lesson" if kind == "education" else "hidden_games")
    assert np.array_equal(x["t"], np.tile(schedule, len(a["ep"])))
    commands = torch.tensor(a["plans"].astype(int)).repeat_interleave(len(schedule), 0)
    data = {k: torch.tensor(v) for k, v in x.items()}
    for s, seed in zip(episodes.SEEDS, SEEDS):
        name = f"bridge_{kind}_{s}"
        if exists(name):
            continue
        m = episodes.sweep.rebuild("store:forecast_detach", s, "p", "cpu")
        out = []
        for j in torch.arange(len(commands)).split(128):
            v = m(data, j, commands[j], detail=True)
            alpha = v[-1]
            valid = data["old_time"][j] >= 0
            feats = {}
            for random, key in [(False, "learned"), (True, "random")]:
                b = binding(seed, random)
                spatial = F.normalize(b.k(data["store"][j].float()), dim=-1) * valid[..., None]
                z = (alpha.flatten(1, 3) @ spatial).view(*alpha.shape[:-1], -1)
                feats[key] = z.half().numpy()
            out.append(dict(score=v[1].numpy(), **feats))
        vals = cat(out)
        if kind == "education":
            np.testing.assert_allclose(vals["score"], load(f"teaching_{s}")["raw"], rtol=1.0e-4, atol=0.0001)
        save(name, **vals)
        log(kind, s, vals["learned"].shape)


if __name__ == "__main__":
    if "--prior" in sys.argv:
        prior()
    else:
        query("education", 896, [26, 62])
        query("hidden_game", 256, [26, 62, 142])

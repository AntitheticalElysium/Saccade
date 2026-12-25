"""Does a more immediate paired cue resolve the observed interference?"""

from .core import torch, np, C, load, save, se, write, log, guard
from .orientation import train, feats, align, CELLS, world


def modified(data, role):
    if role == "original":
        return data
    i = torch.arange(len(data["x"]))
    now = data["x"][i, data["target"]]
    if role == "mixed":
        j = torch.randperm(len(now), generator=torch.Generator().manual_seed(240930))[::2]
        now[j] = data["cue"][j].to(now.dtype)
    return {**data, "cue": now}


@torch.no_grad()
def test(model, d, seed, multi):
    w = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).float()
    choices = []
    for k in range(multi):
        rng = torch.Generator().manual_seed(seed + k)
        score = torch.cat([model(d, j, rng, 0.875) for j in torch.arange(len(d["x"])).split(256)])
        choices.append((score.softmax(1) @ w.T).argmax(1).numpy())
    return np.stack(choices)


def run():
    guard()
    m, _, _ = world("cpu")
    a = torch.eye(16)[..., None] * m.record.b
    lin = (torch.cat([a.real.flatten(1), a.imag.flatten(1)], 1) @ m.belief.record_in[0].weight.T).detach()
    tr, va = [feats(k, align(k), lin) for k in ("train", "valid")]
    z = load("orient")
    other = load("distractors")
    te = feats("dev", z, lin)
    conflict = feats("dev", other, lin)
    std = {"original": z["all_0.875_full"], "recent": z["recent_0.875_full"]}
    hard = {"original": other["all_0.875"], "recent": other["recent_0.875"]}
    for k in ("present", "mixed"):
        models = [train("all", s, modified(tr, k), modified(va, k), suffix="_" + k) for s in [611, 612]]
        std[k] = np.concatenate([test(m, te, 731089, 1) for m in models])
        hard[k] = np.concatenate([test(m, conflict, 33271, 6) for m in models])
    save("exposure", **std, **{"hard_" + k: v for k, v in hard.items()})
    wind = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).numpy()
    st = {}
    for k, p in std.items():
        hit = (wind[p] & z["matching"][None]).any(2)
        q = hard[k]
        correct = (wind[q] & (other["current"] == other["kind"][:, None])[None]).any(2)
        wrong = wind[q, other["slot"]] & ~correct
        st[k] = [f.mean(0) for f in (hit, correct, wrong)]
    result = {}
    for k in ["original", "present", "mixed"]:
        result[k] = {}
        for ref in ["original", "recent"]:
            data = {}
            for name, mode, tag, testset in [
                ("ordinary", 0, z, z["ret"] == 0),
                ("returns", 0, z, z["ret"] == 1),
                ("unique", 0, z, (z["ret"] == 1) & (z["matching"].sum(1) == 1)),
                ("dark", 0, z, (z["ret"] == 1) & z["dark"]),
                ("conflict", 1, other, (other["current"] == other["kind"][:, None]).sum(1) == 1),
                ("lure", 2, other, (other["current"] == other["kind"][:, None]).sum(1) == 1),
            ]:
                data[name] = se(tag["ep"], st[k][mode], testset, st[ref][mode])
            result[k][ref] = data
        log(k, {n: round(x["mean"], 5) for n, x in result[k]["original"].items()})
    write("exposure", result)


if __name__ == "__main__":
    run()

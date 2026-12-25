"""A contrastive diagnostic for translation from the observations available to the agent."""

from reset import *
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


def get_data(path, groups, learn):
    buf = []
    rng = np.random.default_rng(8481)
    for g in groups:
        m = dict(np.load(path / f"meta{g}.npz"))
        p = np.load(path / f"{g}_p.npy", mmap_mode="r")
        v = np.load(path / f"{g}_v.npy", mmap_mode="r")
        for j, n in enumerate(m["length"]):
            # No training or inference access to m['pos'], m['anchor'], m['packed'].
            fst = m["first"][j, :n]
            stream = fst.cumsum()
            loc = m["delta"][j, :n].astype(int).cumsum(0)
            if learn:
                a = rng.integers(0, n - 1, 1000)
                b = a + np.ceil(np.exp(rng.uniform(0, np.log(800), len(a)))).astype(int)
                ok = (b < n) & (stream[b.clip(max=n - 1)] == stream[a])
                a = a[ok]
                b = b[ok]
                dd = loc[b] - loc[a]
                k = (dd[:, None] == MOVES).all(2)
                ok = k.any(1)
                s = np.flatnonzero(ok)
                # Include varied legal displacement magnitudes.
                s = s[:180]
                a, b, lab = a[s], b[s], k[s].argmax(1)
            else:
                b = np.flatnonzero(fst)[1:]
                a = np.zeros_like(b)
                lab = np.full(len(b), -1)
            if not len(b):
                continue

            def inp(t):
                pts = p[j, t][:, SLOT]
                return np.concatenate((pts, np.broadcast_to(v[j, t, None], (*pts.shape[:2], 8))), -1)

            buf.append((inp(a), inp(b), lab, np.full(len(a), 24 * g + j)))
    return [torch.tensor(np.concatenate(z)) for z in zip(*buf)]


class Match(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 16))
        self.alpha = nn.Parameter(torch.tensor(2.4))
        self.ia, self.ib = map(torch.from_numpy, np.concatenate(PAIRS).T)
        self.ix = torch.tensor(np.repeat(np.arange(len(PAIRS)), [len(q) for q in PAIRS]))
        self.count = torch.bincount(self.ix).float()

    def encode(self, a):
        z = self.feat(a.float())
        return F.normalize(z - z.mean(1, keepdim=True), dim=2)

    def forward(self, a, b):
        product = self.encode(a) @ self.encode(b).transpose(1, 2)
        val = product[:, self.ia, self.ib]
        return self.alpha.exp() * torch.zeros(len(a), len(PAIRS)).index_add(1, self.ix, val) / self.count


def train(d):
    torch.manual_seed(1445)
    mdl = Match()
    opt = torch.optim.AdamW(mdl.parameters(), lr=0.003)
    for i in range(6):
        correct = alln = 0
        for ids in torch.randperm(len(d[2])).split(128):
            y = mdl(d[0][ids], d[1][ids])
            loss = F.cross_entropy(y, d[2][ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            correct += int((y.argmax(1) == d[2][ids]).sum())
            alln += len(ids)
        print(i, correct, alln, round(float(mdl.alpha.detach().exp()), 2), flush=True)
    return mdl.eval()


def other_map(world):
    # In crossed panels, the same lane in four variant batches is the same terrain.
    # Exclude that lane even when a panel does not re-use terrain.
    n = len(world)
    ix = (torch.arange(n) + n // 2) % n
    for _ in range(n):
        bad = world[ix] % 24 == world % 24
        if not bad.any():
            return ix
        ix[bad] = (ix[bad] + 1) % n
    raise RuntimeError("no distinct negative")


@torch.no_grad()
def evaluate(m, d, truth):
    a, b, lab, world = d

    def grade(x, y):
        scores = torch.cat([m(r, s) for r, s in zip(x.split(256), y.split(256))]).softmax(-1)
        conf, k = scores.max(1)
        return conf.numpy(), k.numpy()

    conf, k = grade(a, b)
    other = other_map(world)
    assert not (world[other] == world).any()
    wrong, _ = grade(a, b[other])
    if truth is not None:
        diff = (MOVES[k] != truth).any(1)
        moved = (truth != 0).any(1)
    else:
        diff = k != lab.numpy()
        moved = (MOVES[lab.numpy()] != 0).any(1)
    results = {}
    for threshold in (0.0, 0.5, 0.9, 0.99, 0.999):
        choose = conf >= threshold
        results[str(threshold)] = dict(
            n=len(k),
            offsets=int(moved.sum()),
            accepted=int(choose.sum()),
            correct_offset=int((choose & ~diff & moved).sum()),
            wrong=int((choose & diff).sum()),
            false_moves=int((choose & diff & ~moved).sum()),
            other_accepted=int((wrong >= threshold).sum()),
        )
    return results, dict(confidence=conf, pred=MOVES[k], negative=wrong, world=world.numpy())


def run():
    model = train(get_data(panels[3][1], panels[3][2], True))
    torch.save(model.state_dict(), root / "run" / "match.pt")
    origin = np.load(root / "origin_events.npz")
    out = {}
    raw = {}
    for key, path, groups in panels:
        if key in ["older_train", "correlated"]:
            continue
        entries = get_data(path, groups, False)
        np.testing.assert_array_equal(entries[-1].numpy(), origin[key + "_world"])
        results, z = evaluate(model, entries, origin[key + "_truth"])
        raw.update({key + "_" + k: v for k, v in z.items()})
        out[key] = results
        print(key, results["0.0"], results["0.99"], flush=True)
        if key == "phase2_judge":
            out["reacquire"], _ = evaluate(model, get_data(path, groups, True), None)
    (root / "relocalize.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(root / "relocalize.npz", **raw)


if __name__ == "__main__":
    run()

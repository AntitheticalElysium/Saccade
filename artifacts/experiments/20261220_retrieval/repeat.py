"""Diagnose shape-dependent differences between the original 11-way read test and the 2-way crossover."""

import crossover as C
from spatial import trial, ARMS
from crossover import gpu_check, torch, np, ROOT, E, S, MM, data, DEV, R
import json


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.56)
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    read = S.load_reader(S.READER, S.CK, DEV)
    old = np.load(ROOT / "spatial.npz")
    other = np.load(ROOT / "exact_cross.npz")
    ref = old["sc"][:, :, [0, 8], :2]
    dif = abs(other["y"][:, :, 0] - ref)
    # All worlds with any class change, plus the worst numeric differences.
    selected = np.unique(old["w"][np.argsort(dif.max((1, 2, 3)))[-8:]])
    rows = []
    for w in selected:
        x = data(int(w), m)
        x.bp = E.beliefs(m, x, MM.Experience(x, x.z))[0]
        for j, i in enumerate(np.flatnonzero(old["w"] == w)):
            t, c = old["meta"][i, :2]
            seed = 1203217 + int(w) * 40 + j * 3
            a = trial(m, x, h, read, int(t), int(c), seed)[0][:, [0, 8], :2]
            b = C.grade(m, x, h, read, [x.bp], int(t), int(c), seed)[0][:, 0]
            # Keep the original width and duplicate the two tested conditions.
            f = R.memory(x, [int(t)])
            n = max(1, min(len(ARMS), 115000 // max(len(f.evt), 1)))
            ctx = R.context(m, x, f.t, True, seed)
            noise = R.random_noise(2, seed + 1)
            y = []
            for cut in [False, True]:
                g = S.expand(f, 2 * n)
                index = int(np.searchsorted(R.SLOT, c))
                hook = C.Switch(h, torch.full((2 * n,), cut, device=DEV), index)
                with C.T.autocast(DEV, m.cfg):
                    h.inputs(g)
                    p, v = R.predict(
                        m,
                        S.multiply(ctx, 2 * n),
                        g,
                        hook,
                        tuple(u.repeat_interleave(n, 0) for u in noise),
                        steps=4,
                    )
                hit = S.probe(p, v, read)[:, c].argmax(-1) == int(x.z["packed"][t, c])
                err = (p[:, c] - x.p[t, c].float()).square().mean(-1)
                y.append(torch.stack([err, hit.float()], 1)[::n].cpu().numpy())
            same_width = np.stack(y, 1)
            diff = lambda z: abs(z - ref[i]).max((0, 1)).tolist()
            rows.append(
                dict(
                    w=int(w),
                    i=int(i),
                    width=n,
                    old=diff(a),
                    reduced=diff(b),
                    matched=diff(same_width),
                    historical=diff(other["y"][i, :, 0]),
                )
            )
    (ROOT / "repeat.json").write_text(json.dumps(rows, indent=1) + "\n")
    for k in ["old", "reduced", "matched", "historical"]:
        print(k, np.max([row[k] for row in rows], axis=0))


if __name__ == "__main__":
    run()

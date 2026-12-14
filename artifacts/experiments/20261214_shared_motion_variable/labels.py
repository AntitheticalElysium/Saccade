"""Independent camera and sensor checks on the selected TRAIN examples. Geometry below is judge-only."""

import torch, numpy as np, json
from saccade import data as D, train as T
from .core import OUT, B, dump


def main():
    cfg = T.load_cfg()
    eps = {e.key: e for e in D.load_split(cfg)["train"]}
    info = json.load(open(OUT / "context_73034_native.json"))
    poses = []
    acts = []
    for name, l in info["samples"]:
        e = eps[name]
        idx = l + np.arange(info["length"])
        xy = D.position(cfg["memory"]["sensor"], e, idx)
        poses.append(np.diff(xy, axis=0)[7:])
        acts.append(D.episode_fields(e)["actions_taken"][idx[7:-1]].numpy())
    d = np.stack(poses)
    a = np.stack(acts)
    protos = np.unique(d.reshape(-1, 2), axis=0)
    records = []
    for i in np.unique(a):
        n = int((a == i).sum())
        vals, ns = np.unique(d[a == i], axis=0, return_counts=True)
        records.append(dict(cmd=int(i), n=n, modes=len(vals), counts=ns.tolist()))
    cases = 0
    hit = 0
    correct = 0
    potential = 0
    s = B.load(B.folder(73034, "native") / "world_280.pt")
    get = lambda k: s["denoiser.place.location." + k].numpy()
    W, world, psi = get("W"), get("world"), get("psi")
    cells = np.where(world)[0]

    def corr(step):
        return np.cos(psi[cells, None, :] - psi[None, cells, :] + (W @ step)[None, None]).mean(-1)

    for real in protos:
        for alternate in protos:
            if (real == alternate).all():
                continue
            step = alternate - real
            score = corr(step)
            valid = score.max(1) > cfg["memory"]["null_score"]
            source = cells[score.argmax(1)]
            expected = cells + step[0] * 9 + step[1]
            overlap = ((cells % 9 + step[1]) >= 0) & ((cells % 9 + step[1]) < 9) & np.isin(expected, cells)
            cases += 1
            hit += int(valid.sum())
            correct += int((valid & overlap & (source == expected)).sum())
            potential += int(overlap.sum())
    out = dict(
        sites=int(d.shape[0] * d.shape[1]),
        moved=int(d.any(-1).sum()),
        by_command=records,
        protos=protos.tolist(),
        cells=len(cells),
        ordered_pairs=cases,
        matching=correct,
        all_matches=hit,
        possible=potential,
    )
    dump(OUT / "labels.json", out)
    print(out)


if __name__ == "__main__":
    main()

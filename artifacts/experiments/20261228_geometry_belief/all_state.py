"""Observe all 98,304 coefficients of the recurrent matrices at the same moments as the identity questions.
The recurrent output and the immediate percept are never given a gradient. All rendering occurred earlier.
"""

import numpy as np, torch
from collections import defaultdict
import json, time, sys
from pathlib import Path
from unittest.mock import patch
import native as N, inside, twins
from variants import replacement
from native import OUT, PICK, ROOT, M, GROUPS


def location(k):
    path = OUT / f"matrix{k}"
    path.mkdir(exist_ok=True)
    return path


def questions(g):
    z = np.load(OUT / f"survey{g}.npz")
    v = z["where"]
    unit = v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=0.00001)
    mask = (
        (z["when"] >= 65)
        & (z["noticed"] < 1500)
        & (np.linalg.norm(v, axis=-1) > 0.05)
        & (np.arange(6) != z["goal"][..., None])
    )
    i, j = np.triu_indices(6, 1)
    pair = mask[:, :, i] & mask[:, :, j] & ((unit[:, :, i] * unit[:, :, j]).sum(-1) < 0.5)
    return z, pair, i, j, unit


def reassign(g, j, c, details):
    trial = twins.CASES.get(f"{g}-{j}")
    if not trial:
        return
    src = np.load(twins.SRC / f"{g}-{j}.npz")
    proof = json.loads(str(src["stats"]))
    keep = np.array(trial["indices"])[proof["qualified"]]
    if len(keep) == 0:
        return
    never = np.array(trial["never"])[proof["qualified"]]
    cols = details["colours"][j].copy()
    i, l = trial["i"], trial["j"]
    cols[[i, l]] = cols[[l, i]]
    z = {n: v.clone() for n, v in c.items()}
    z["frames"][0, src["time"], :, :, :3] = torch.from_numpy(src["image"])
    z["felt"][0, :, 3:] = torch.from_numpy(cols[details["requested"][j]])
    for q in PICK[keep]:
        assert torch.equal(z["frames"][0, q - 64 : q + 1], c["frames"][0, q - 64 : q + 1])
        assert torch.equal(z["felt"][0, q - 64 : q + 1], c["felt"][0, q - 64 : q + 1])
    for q in PICK[keep[never]]:
        assert torch.equal(z["felt"][0, : q + 1], c["felt"][0, : q + 1])
    return z, keep, never, i, l


def hooks(net):
    keep = defaultdict(list)

    def capture(m, matrix, turn):
        limit = turn.size(-1) * 2
        values = torch.cat([M.rope(matrix[..., :limit], -turn.unsqueeze(-2)), matrix[..., limit:]], -1)
        keep[m].append(values[0].transpose(0, 1).contiguous())

    method = replacement(
        inside.instrument,
        [
            (
                "            zm, za = reduce(m, mat, theta)",
                "            capture(m,mat,theta)\n            zm, za = reduce(m, mat, theta)",
            )
        ],
        capture=capture,
    )
    forward, _, _, clear, _, _ = method(net)

    def start():
        keep.clear()
        clear()

    def load(use):
        return torch.cat([torch.cat(keep[l])[use] for l in net.belief.mixers], 1)

    return forward, start, load


def check_projection(full, g, j, idx, edited=False):
    src = twins.DEST if edited else OUT / "inner2"
    want = torch.from_numpy(np.load(src / f"{g}-{j}.npz")["sketch"][idx])
    rng = torch.Generator().manual_seed(1973)
    preds = []
    for l in range(6):
        u, v = (torch.randn(4, 64, n, generator=rng) / 8 for n in (12, 4))
        preds.append((u.mT @ full[:, l * 4 : l * 4 + 4] @ v).flatten(1))
    delta = (torch.cat(preds, 1) - want).abs().max().item()
    assert delta < 0.0001, delta
    return delta


@torch.no_grad()
def run(k):
    net, cfg, meta = N.network(k)
    dest = location(k)
    infofile = dest / "source.json"
    if infofile.exists():
        assert json.loads(infofile.read_text()) == meta
    else:
        infofile.write_text(json.dumps(meta))
    f, clear, load = hooks(net)

    def state(c, idx, denied):
        a, emb, _, _ = N.project(net, c)
        clear()
        with patch.object(M.FunctionalMamba3, "forward", f):
            result, st = N.recall(net, cfg, c, a, emb)
        z = load(idx)
        assert z.shape == (len(idx), 24, 64, 64)
        y = result["belief"][0, PICK[idx]]
        if denied:
            clear()
            with patch.object(M.FunctionalMamba3, "forward", f):
                solo = N.replay(net, c, emb)
            zz = load(idx)
            return z, y, zz, solo[0, PICK[idx]]
        return z, y, None, None

    tic = time.monotonic()
    for g in [*GROUPS["train"], *GROUPS["early"], *GROUPS["dev"]]:
        survey, eligible, l, r, unit = questions(g)
        for j in range(24):
            file = dest / f"{g}-{j}.npz"
            if file.exists():
                continue
            at, ab = np.where(eligible[j])
            if not len(at):
                continue
            ids, idx = np.unique(at, return_inverse=True)
            c = N.record(g, j)
            edit = reassign(g, j, c, survey)
            z, h, zero, public = state(c, ids, edit is not None)
            assert z.half().isfinite().all()
            values = dict(
                mat=z.half().numpy(),
                out=h.numpy(),
                pick=ids,
                owner=idx,
                col=np.stack([l[ab], r[ab]], 1),
                bearing=unit[j, at, l[ab]] - unit[j, at, r[ab]],
                episode=24 * g + j,
            )
            if k == 2:
                true = np.load(OUT / "native2" / file.name)["belief"][ids]
                assert np.max(abs(values["out"] - true)) < 1.0e-5
                values["gap"] = check_projection(z, g, j, ids)
            if edit:
                alternative, take, strict, a, b = edit
                change, belief, no, nopub = state(alternative, take, True)
                a1 = np.searchsorted(ids, take)
                assert np.array_equal(ids[a1], take)
                lookup = {(p, int(i), int(m)): u for u, (p, i, m) in enumerate(zip(at, l[ab], r[ab]))}
                ctr = [lookup[q, a, b] for q in take]
                assert np.array_equal(idx[ctr], a1)

                def amount(x, y):
                    x = x.flatten(1)
                    return ((x - y.flatten(1)).norm(dim=-1) / x.norm(dim=-1).clamp_min(1.0e-5)).numpy()

                shifts = [
                    amount(x[a1], y) for x, y in [(z, change), (h, belief), (zero, no), (public, nopub)]
                ]
                values.update(
                    alt_mat=change.half().numpy(),
                    alt_out=belief.numpy(),
                    ctr=np.array(ctr),
                    never=strict,
                    change=np.stack(shifts),
                )
                if k == 2:
                    values["altgap"] = check_projection(change, g, j, take, True)
            with file.with_suffix(".part").open("wb") as out:
                np.savez(out, **values)
            file.with_suffix(".part").replace(file)
            if j % 4 == 3:
                print(g, j, len(ids), round(time.monotonic() - tic, 1), flush=True)
        N.D.shard.cache_clear()
    print("done", k, len(list(dest.glob("*.npz"))), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))

"""Evidence accumulation in the initial coordinate frame. Ground pose never enters a prediction."""

from abstain import *


@torch.no_grad()
def test(net, folder, groups, null):
    rows = []
    for g in groups:
        m = dict(np.load(folder / f"meta{g}.npz"))
        p = np.load(folder / f"{g}_p.npy", mmap_mode="r")
        v = np.load(folder / f"{g}_v.npy", mmap_mode="r")
        for j, n in enumerate(m["length"]):
            start = np.flatnonzero(m["first"][j, :n])
            if len(start) < 2:
                continue
            span = np.minimum(16, np.diff(np.r_[start, n])[1:])
            steps = start[1:, None] + np.arange(16)
            absolute = np.minimum(steps, n - 1)
            delta = m["delta"][j, absolute].astype(int).cumsum(1)

            def sense(t):
                return np.concatenate(
                    [
                        p[j, t][..., SLOT, :].astype("f"),
                        np.broadcast_to(v[j, t][..., None, :], (*np.shape(t), len(SLOT), 8)),
                    ],
                    -1,
                )

            rows.append(
                (
                    sense(np.zeros(len(span), int)),
                    sense(absolute),
                    delta,
                    span,
                    np.full(len(span), g * 24 + j),
                )
            )
    ref, seen, delta, span, world = map(np.concatenate, zip(*rows))
    idx = other_map(torch.tensor(world)).numpy()
    # For each candidate reset frame use only earlier observations and displacements available now.
    out = {}
    table = np.full((41, 41), -1)
    table[tuple((MOVES + 20).T)] = np.arange(len(MOVES))
    support = table[
        tuple(np.moveaxis((MOVES[None, None, :, :] + 20 + delta[:, :, None, :]).clip(0, 40), -1, 0))
    ]
    for mode, view in [("same", ref), ("other", ref[idx])]:
        aa = torch.tensor(view).repeat_interleave(16, 0)
        bb = torch.tensor(seen).flatten(0, 1)
        score = (
            torch.cat([net(u, z) for u, z in zip(aa.split(256), bb.split(256))])
            .reshape(len(view), 16, -1)
            .numpy()
        )
        # A frame outside the overlap region contributes neutral evidence for a translation.
        z = np.take_along_axis(score, support.clip(0), axis=2)
        if null:
            r = z - score[:, :, -1:]
        else:
            r = z - score.mean(2, keepdims=True)
        valid = (support >= 0) & (np.arange(16)[None, :, None] < span[:, None, None])
        r = np.where(valid, r, 0.0).cumsum(1)
        for k in [1, 4, 8, 16]:
            pooled = r[:, k - 1] / np.minimum(span, k)[:, None]
            if null:
                pooled = np.c_[pooled, np.zeros(len(pooled))]
            rank = softmax(pooled, axis=1)[:, : len(MOVES)]
            out[mode + str(k)] = (MOVES[rank.argmax(1)], rank.max(1))
        del aa, bb
    return out


def main():
    origin = np.load(root / "origin_events.npz")
    results = {}
    for name, kind, weights in [("closed", Match, "match"), ("open", Open, "reg_with_null")]:
        net = kind().eval()
        net.load_state_dict(torch.load(root / f"run/{weights}.pt", map_location="cpu", weights_only=True))
        for key, path, groups in panels:
            if key not in ["forecast", "phase2_judge", "ind0", "ind1"]:
                continue
            out = test(net, path, groups, kind == Open)
            tr = origin[key + "_truth"]
            for k in (1, 4, 8, 16):
                pred, conf = out["same" + str(k)]
                wrong = out["other" + str(k)][1]
                use = conf >= 0.90
                moved = (tr != 0).any(1)
                err = (tr != pred).any(1)
                data = dict(
                    n=len(err),
                    moved=int(moved.sum()),
                    corrected=int((use & moved & ~err).sum()),
                    forced_errors=int(err.sum()),
                    accepted=int(use.sum()),
                    wrong=int((use & err).sum()),
                    false_moves=int((use & err & ~moved).sum()),
                    false_accept=int((wrong >= 0.90).sum()),
                    fallback=int(((~use & moved) | (err & use)).sum()),
                )
                results.setdefault(name, {}).setdefault(key, {})[k] = data
                print(name, key, k, data, flush=True)
    (root / "sequence.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Conditional ranking by the added term alone on the long archive. No model updates or evaluation targets enter scoring."""

from access import Family, RUN, ROOT, P, D, F, json, torch, np
from pathlib import Path
import sys

sys.path.insert(0, str(P / "20261219_phase4"))
from grade import estimates

DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
CHOICES = {"cow": [1, 2, 3, 4, 6, 8], "drink": [1, 2, 3, 4], "plant": [1, 2, 4, 6, 8]}


def sources(label, i, z, tag):
    name = "raw" if tag == "drink" else "food"
    pre = label[name][i].astype(int)
    delta = label["d" if tag == "drink" else "f"][i]
    unique = (np.minimum(9 - pre[:, None], CHOICES[tag]) == delta[:, None]).sum(-1) == 1
    return label["time"][i][unique & label[tag][i] & ~label["dead"][i]] + 1


def fast(t):
    return torch.from_numpy(np.asarray(t).copy())


def assess(score, valid, goal, exact, action):
    # Half credit to ties in percentile. Only a descriptive top-1 in tie-free ranks.
    n = valid.sum(1)
    useful = goal & valid
    assert useful.any(1).all()
    best = score.masked_fill(~valid, -torch.inf).argmax(1)
    p = score.masked_fill(~valid, -torch.inf).softmax(1)
    selected = lambda arr: arr.gather(1, best[:, None])[:, 0]
    ref = score.gather(1, exact[:, None])
    measures = {
        "first_match": selected(action),
        "first_valid_event": selected(useful),
        "n": n,
        "mass": (p * useful).sum(1),
        "base_mass": useful.sum(1) / n,
        "act_mass": (p * action).sum(1),
        "base_act": (valid & action).sum(1) / n,
    }
    for k, mask in [("rank", valid), ("in_action", action & valid)]:
        x = (mask * ((score < ref).float() + 0.5 * (score == ref).float())).sum(1) - 0.5
        measures[k] = x / (mask.sum(1) - 1).clamp_min(1)
    return measures


@torch.no_grad()
def run(arm):
    torch.set_num_threads(2)
    f = Family(arm)
    if arm == "init":
        # Recreate the exact RNG stream up through the initial Family, before any update.
        import access

        torch.manual_seed(access.SEED)
        base = torch.load(access.CK, map_location="cpu", mmap=True, weights_only=False)
        m = access.M.M0(base["cfg"])
        m.load_state_dict(base["model"])
        access.DEV = torch.device("cpu")
        access.Gaze(m, base)
        access.GlobalRead("belief")
        f = Family("copy")
        # The disabled arm only saw decoupled weight decay. Check each row direction.
        mirror = torch.load(RUN / "fit_absent.pt", map_location="cpu", mmap=True, weights_only=False)
        for k, v in f.state_dict().items():
            z = mirror["family"][k]
            assert F.cosine_similarity(v, z).min() > 0.99999, k
        del mirror, base, m
    else:
        ck = torch.load(RUN / f"fit_{arm}.pt", map_location="cpu", mmap=True, weights_only=False)
        assert ck["next"] == 9
        f.load_state_dict(ck["family"])
    d = dict(np.load(P / "20261219_belief_audit/counters.npz"))
    rec = []
    for g in range(9, 13):
        lb = dict(np.load(P / f"20261218_request_audit/run/logged{g}.npz"))
        z = dict(np.load(DATA / f"meta{g}.npz"))
        mem = {k: np.load(DATA / f"{g}_{k}.npy", mmap_mode="r") for k in ["p", "v", "bp"]}
        for i in range(24):
            world = g * 24 + i
            ix = np.flatnonzero(d["world"] == world)
            if not len(ix):
                continue
            n = int(z["length"][i])
            ids = np.arange(n)
            pre = (ids - 1).clip(min=0)
            acts = z["act"][i, pre].astype(int)
            acts[z["first"][i, :n]] = -1
            x = np.c_[mem["p"][i, pre].reshape(n, -1), mem["v"][i, pre]].astype("f")
            inputs = (fast(x), fast(acts), fast(mem["bp"][i, :n]).float())
            code = f.write(*inputs)
            items = {k: sources(lb, i, z, k) for k in CHOICES}
            goal = np.stack([np.isin(ids, items[k]) for k in d["tag"][ix]])
            exact = d["source"][ix] + 1
            assert goal[np.arange(len(ix)), exact].all()
            assert (acts[exact] == 5).all()
            life = z["life"][i, :n]
            for mode in ["before", "arrival"]:
                t = d["t"][ix] + int(mode == "arrival")
                valid = (acts[None] >= 0) & (((ids[None] + 5) <= t[:, None]) | (life[None] < life[t, None]))
                target = goal & (life[None] < life[t, None])
                assert valid[np.arange(len(ix)), exact].all()
                if mode == "arrival":
                    assert (acts[t] == 5).all()
                allowed = acts[t] != -1
                common = (
                    fast(valid),
                    fast(target),
                    fast(exact).long(),
                    fast(np.broadcast_to(acts == 5, valid.shape)),
                )
                qargs = tuple(x[t] for x in inputs)
                for name, reader in f.ask.items():
                    if arm == "init" and name != "belief":
                        continue
                    q = reader(*qargs)
                    sim = torch.einsum("thd,jhd->tjh", q, code) / (D**0.5)
                    v = assess(sim.mean(-1), *common)
                    # Softmax separately for each head as an additional descriptive calibration.
                    w = sim.masked_fill(~common[0][..., None], -torch.inf).softmax(1)
                    v["head_mass"] = ((w.mean(-1)) * common[1]).sum(1)
                    v["head_act"] = ((w.mean(-1)) * common[3]).sum(1)
                    v["same_input"] = (q * code[t]).sum(-1).mean(-1) / D**0.5
                    if arm == "init":
                        assert torch.allclose(
                            v["same_input"][allowed],
                            torch.full_like(v["same_input"][allowed], D**0.5),
                            rtol=1e-4,
                        )
                    row = {k: t1.numpy()[allowed] for k, t1 in v.items()}
                    rec.append((mode, name, ix[allowed], row))
    out = {}
    raw = {}
    for mode, name, _, _ in rec:
        tag = mode + "_" + name
        if tag in out:
            continue
        selected = [x for x in rec if x[:2] == (mode, name)]
        index = np.concatenate([a[2] for a in selected])
        arr = {k: np.concatenate([a[3][k] for a in selected]) for k in selected[0][3]}
        out[tag] = estimates(d["world"][index], arr)
        raw.update({tag + "_" + k: v for k, v in dict(index=index, **arr).items()})
        print(
            arm, tag, len(index), {k: round(float(v.mean()), 5) for k, v in arr.items() if k != "n"}, flush=True
        )
    np.savez_compressed(ROOT / f"address_{arm}.npz", **raw)
    (ROOT / f"address_{arm}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a)

"""Re-examine chaining and focus after all 25.6M observations, with no motor."""

from forecast import D, REVIEW, R
import numpy as np
import sys, time, json

GAMES = np.linspace(0, 143, 48).astype(int)


def full():
    import base as B
    import visual_focus as trial, judge as J, exam as E

    torch = B.torch
    assert (B.BASE / "ckpt_10.pt").samefile(B.BASE / "latest.pt")
    torch.cuda.set_per_process_memory_fraction(0.85)
    B.TR.pin_kernels()
    torch.manual_seed(0)
    ck = torch.load(B.BASE / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    m = B.M.M0(cfg).to("cuda").eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    assert trial.AS is B.AS and B.M is J.M and B.WORLD == "craftax"
    assert "motor" not in ck
    chk = trial.Observe(m.denoiser.place)
    splits = B.D.load_split(cfg)
    start = time.monotonic()
    with torch.no_grad(), B.TR.autocast(J.DEV, cfg):
        reader = J.Reader(m, cfg, [e for e in splits["monitor"] if e.world])
        panel = J.Panel(splits)
        for i in GAMES:
            path = R / f"depth10_{i}.npz"
            if path.exists():
                continue
            times, kind = panel.frames(i)
            rare = np.argsort(-np.isin(kind, E.FAR[1:]).sum(1), kind="stable")[:4]
            selected = np.sort(
                np.r_[rare, [j for j in np.argsort(-(kind == 1).sum(1), kind="stable") if j not in rare][:4]]
            )
            eps = panel.worlds[i]
            w, st = J.life(m, cfg, eps, [0, eps[0].shard, eps[0].slot])
            st.rekey(m.denoiser.place.fields, st.t)
            pieces = []
            counts = []
            gaps = []
            for j in selected.astype(int):
                t = int(times[j])
                which = torch.as_tensor(kind[j], device=J.DEV)
                x, y, v, names = chk.draw(m, cfg, w, st, t, which, reader)
                ids = torch.stack([torch.full_like(which, i), torch.full_like(which, t), which], 1).float()
                pieces.append(torch.cat([ids, x, y], 1)[which >= 0].cpu().numpy())
                counts.append(v.cpu().numpy())
                gaps.append(chk.gap)
            with path.with_suffix(".part").open("wb") as h:
                np.savez_compressed(
                    h,
                    rows=np.concatenate(pieces),
                    counts=np.concatenate(counts),
                    names=names,
                    maxerr=max(gaps),
                    proxy=reader.error,
                )
            path.with_suffix(".part").replace(path)
            del w, st
            print(i, len(pieces), round(time.monotonic() - start, 2), flush=True)


def report():
    sys.path.insert(0, str(REVIEW))
    from paired import estimate, bootstrap, ci

    rows = [dict(np.load(R / f"depth10_{i}.npz")) for i in GAMES]
    group = np.concatenate([q["rows"] for q in rows]).astype(float)
    names = rows[0]["names"].tolist()
    orig = np.load(R / "whole_new_10.npz")["rows"]
    keep = []
    for i, q in zip(GAMES, rows):
        take = orig[(orig[:, 0] == i) & np.isin(orig[:, 1], q["rows"][:, 1])]
        np.testing.assert_array_equal(q["rows"][:, :3], take[:, :3])
        keep.append(take)
    baseline = np.concatenate(keep)
    ref = {}
    for key in ("normal", "silent"):
        x = group[:, 3 + names.index(key)]
        y = baseline[:, 3 + (key == "silent")].astype(float)
        ref[key] = dict(
            corr=float(np.corrcoef(x, y)[0, 1]),
            absolute=float(np.abs(x - y).mean()),
            worst=float(np.abs(x - y).max()),
            ratio=x.mean() / y.mean(),
        )
        assert ref[key]["corr"] > 0.99, ref[key]
    out = dict(controls=ref, entries=len(group), max_normalization=max(float(v["maxerr"]) for v in rows))
    for k, tag in enumerate(["visible", "same_life", "earlier_life", "revised", "angled", "unseen"]):
        sub = group[group[:, 2] == k]
        if not len(sub):
            continue
        ids, u = np.unique(sub[:, 0], return_inverse=True)
        change = out[tag] = dict(cells=len(sub), worlds=len(ids))
        for test, offset in [("all", 3), ("full_noise", 3 + len(names))]:
            values = sub[:, offset : offset + len(names)]
            sums = np.stack([np.bincount(u, t) for t in values.T], 1)
            boot = bootstrap(len(ids)) @ sums
            change[test] = {key: ci(col / boot[:, 0] - 1) for key, col in zip(names, boot.T)}
        print(
            tag,
            len(sub),
            "fixed questions / one / preserve mass",
            *[np.round(change["all"][s], 4) for s in ("blind_target", "one", "mass1")],
        )
    cases = np.concatenate([p["counts"] for p in rows])
    owners = np.repeat(GAMES, [len(p["counts"]) for p in rows])
    for j, k in enumerate(("visible", "same_life", "earlier_life", "revised")):
        hits = cases[:, 0] == j
        if not np.any(hits):
            continue
        out[k]["heads"] = dict(
            zip(
                ("offers", "different", "over_null", "strong", "abstain", "peak"),
                estimate(cases[hits, 2:].T, owners[hits]),
            )
        )
    (D / "depth10.json").write_text(json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")


if __name__ == "__main__":
    (full if sys.argv[1] == "run" else report)()

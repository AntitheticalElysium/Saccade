"""Offline route and accounting checks using stored S1 data. No new draws or interventions."""

from .common import AM, CK, M, RUN, READ, cohort, np, torch, samples, reader, npz, report, info
from .capture import restore, state


@torch.no_grad()
def run():
    d = npz("raw")
    x = samples()
    r = reader("cpu")
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]["memory"]
    prefix = "denoiser.place.location."
    params = {k[len(prefix) :]: v for k, v in ck["model"].items() if k.startswith(prefix)}
    loc = M.Location(len(params["W"]))
    loc.load_state_dict(params)
    cells = loc.world.nonzero().flatten()
    missing = []
    for j in np.flatnonzero(d["n"] == 0):
        e, t, c = (int(d[k][j]) for k in ["episode", "t", "slot"])
        pos = restore(RUN / f"encoded_{e:04d}.pt")["pos"]
        assert loc.world[c]
        q = loc.sightings(loc.phase(pos[t]))[cells == c]
        a = loc.sightings(loc.phase(pos[:t]))
        scores = ((a @ q.T).squeeze(-1) / len(loc.W)).max(-1).values
        old = scores[: t - cfg["window"]].max()
        recent = scores[-cfg["recent"] :].max()
        assert old.double() <= cfg["null_score"] or recent > old
        missing.append(
            dict(
                game=e,
                t=t,
                slot=c,
                old_best=old.item(),
                recent_best=recent.item(),
                threshold=cfg["null_score"],
                recent_wins=bool(recent > old),
                exact_pose=bool((pos[: t - cfg["window"]] == pos[t]).all(-1).any()),
            )
        )
    # Descriptive denominator, using only saved outcomes before any treatment.
    y, masks = AM.panels(cohort(), x["episode"], x["time"])
    n = len(x["prior_p"])
    rows = np.unique(d["i"])

    def probe(p, light):
        return (
            r(torch.cat([p[:, :63], light[:, None, :].expand(-1, 63, -1)], -1).flatten(0, 1).half())["terr"]
            .argmax(1)
            .view(-1, 63)
        )

    facts = probe(torch.tensor(x["generated_p"][rows]), torch.tensor(x["generated_v"][rows]))
    got = [restore(state(i)) for i in rows]
    back = probe(torch.stack([a["pred"] for a in got]), torch.stack([a["light"] for a in got]))
    pred = facts != back
    assert not pred[np.searchsorted(rows, d["i"]), d["slot"]].any()
    del got
    # S1 saved prior draws for its control cohort only.
    d = {k: v[d["second"] == 0] for k, v in d.items()}
    i, c = d["i"], d["slot"]
    prior = r(torch.tensor(np.c_[x["prior_p"][i, c], x["prior_v"][i]]).half())["terr"].argmax(1).numpy()
    old = d["probe_original"] == d["old"]
    cond = d["probe_same"] == d["truth"]
    fact = d["probe_original"] == d["truth"]
    z = dict(
        coefficients=torch.load(READ / "coef.pt", map_location="cpu", weights_only=False)["coef"].tolist(),
        unsupported=missing,
        terrain_compared=pred.numel(),
        terrain_disagree=pred.sum().item(),
    )
    k = d["second"] == 0
    stats = {}
    for name, m in [
        ("all", k),
        ("original_wrong", k & ~fact),
        ("wrong_both", k & ~fact & (prior != d["truth"])),
        ("wrong_memory_only", k & ~fact & (prior == d["truth"])),
        ("original_reversion", k & old),
        ("original_hit", k & fact),
    ]:
        stats[name] = dict(
            n=int(m.sum()),
            correct_in_packed_F=int(cond[m].sum()),
            correct_in_packed_AB=int(d["AB_same"][m].sum()),
            rescued=int((d["AB_same"] & ~cond & m).sum()),
            lost=int((~d["AB_same"] & cond & m).sum()),
            class_mismatch=int((d["probe_same"][m] != d["probe_original"][m]).sum()),
        )
    z["primary"] = stats
    p, v = (torch.tensor(x[key]) for key in ["generated_p", "generated_v"])
    saved = torch.cat([probe(a, b) for a, b in zip(p.split(256), v.split(256))]).numpy()
    z["prevalence"] = {}
    for label, end in [("controls", n), ("ordinary", len(y))]:
        z["prevalence"][label] = {"frames": end}
        for key in ["clear", "unseen", "recent", "archive", "archive_changed", "archive_after_seen_change"]:
            mask = masks[key][:end]
            z["prevalence"][label][key] = dict(
                cells=int(mask.sum()),
                frames=int(mask.any(1).sum()),
                mistakes=int(((saved[:end] != y[:end]) & mask).sum()),
            )
    report("audit", z)
    info(z)


if __name__ == "__main__":
    run()

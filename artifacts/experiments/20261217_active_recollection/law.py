"""Paired hidden-law test. No crop, state carry, viewpoint or key from after the queried outcome is used to predict it."""

from .core import (
    np,
    torch,
    M,
    D,
    GC,
    R,
    W,
    DEV,
    RUN,
    save,
    load,
    log,
    write,
    sys,
    guard,
    exists,
    time,
    world,
    coeff,
    peak,
    se,
)
from . import acquire
from .sites import labels, offsets
from saccade.eval import ap1_replay as RR, ap1
from torch import nn


def prefix(m, cfg, src, role, row):
    e, t, h, *_ = row
    eps, off, tape, _, _ = src
    z = load(f"shifted_{role}_{e:05d}")
    records = [(e, 1, j, *tape[off[e] + j]) for j in range(t + 2)]
    d = {
        k: torch.tensor(v, device=DEV).repeat_interleave(2, 0)
        for k, v in D.gather(eps, [records], sensor=cfg["memory"]["sensor"]).items()
        if k != "target"
    }
    d["frames"] = torch.tensor(np.stack([z["base"], z["images"]]), device=DEV)
    assert torch.equal(d["frames"][0, t - 8 : t + 1], d["frames"][1, t - 8 : t + 1])
    np.testing.assert_allclose(d["reward"][1, 1 : t + 1].cpu().numpy(), z["rewards"][:t], atol=1.0e-6)
    a = acquire.prepare(m, cfg, d, 411009 + int(e), paired_noise=True)
    obs, ri, rs, tokens, y, pred, bm, code, noise, eps, reads = a
    diff = (
        abs(d["frames"][0, : t + 1].float() - d["frames"][1, : t + 1])
        .reshape(t + 1, 9, 7, 9, 7, 3)
        .amax((0, 2, 4, 5))
        .reshape(81)
    )
    bank = torch.stack([r[:, t + 1, :81] for r in reads.values()], 2).flatten(-2)
    out = dict(
        cue=obs.p.half(),
        light=obs.v.half(),
        command=d["action"],
        prior=pred[:, t + 1],
        state=y[:, 2 * t],
        recent=ri[:, t + 1].half(),
        projection=m.record and m.belief.record_in[0](ri[:, t + 1]),
        archive=bank.half(),
        changed=diff,
        obs=obs.fix,
    )
    return d, a, {k: v.cpu().numpy() for k, v in out.items()}


def draw(m, cfg, ev, d, a, t):
    obs, ri, rs, tokens, y, pred, bm, code, noise, eps, reads = a
    den = m.denoiser
    past = slice(t - 7, t + 1)
    cache = GC.prefix_cache(
        den,
        tuple(x[:, past] for x in noise),
        code[:, past],
        d["prev_action"][:, past],
        (bm[:, past], ri[:, past]),
        obs.fix[:, past],
        M.PlaceReads(den.place, {s: x[:, past] for s, x in reads.items()}),
        d["position"][:, past],
    )
    j = t + 1
    st = M.PlaceStream(den.place, 2, DEV)
    st.frame = (d["position"][:, j : j + 1], d["ts"][:, j : j + 1], d["episode"][:, j : j + 1])
    st.values = [
        torch.cat([r[:, j : j + 1, :81], r[:, j : j + 1, 90:]], 2).flatten(-2) for r in reads.values()
    ]

    def score(take, prior, record, stored):
        ix = torch.full((16,), int(take), device=DEV, dtype=torch.long)
        bank = RR.pick_bank(st, ix * 0 + stored, torch.ones((len(ix), 1, 2), dtype=torch.long, device=DEV))
        out = RR.draw(
            ev,
            m,
            RR.pick_cache(cache, ix),
            bank,
            d["prev_action"][ix, j : j + 1],
            pred[ix * 0 + prior, j : j + 1],
            ri[ix * 0 + record, j : j + 1],
            int(17632 + 49 * t),
        )
        return {k: out[k].float().cpu().numpy() for k in ["p", "v"]}

    probes = [(0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 0, 0)]
    y = [score(*z) for z in probes]
    return {"sample_" + k: np.stack([v[k] for v in y]) for k in y[0]}


@torch.no_grad()
def run(role, smoke=False):
    torch.cuda.set_per_process_memory_fraction(0.53)
    m, cfg, split = world()
    R.install(m, coeff()).requires_grad_(False)
    ck = torch.load(W / "ckpt_10.pt", mmap=True, map_location="cpu", weights_only=False)
    ev = ap1.Evaluation(ck, RUN / "unused", True, DEV)
    ev.eye = ev.rollout(m)
    src = acquire.capture.source(role, split)
    jobs = load("rule_" + role)["rows"]
    tic = time.monotonic()
    if smoke:
        jobs = jobs[[jobs[:, 1].argmax()]]
    for k, row in enumerate(jobs):
        n = f"experience_{role}_{k:04d}"
        if not smoke and exists(n):
            continue
        guard()
        d, a, out = prefix(m, cfg, src, role, row)
        e, t, h = row[:3]
        if role == "dev":
            output = draw(m, cfg, ev, d, a, t)
            if smoke:
                # No target leak: switch the final observation but keep the sensor pose and earlier evidence.
                alt = dict(d)
                alt["frames"] = d["frames"].clone()
                alt["frames"][:, t + 1] = 0
                test = acquire.prepare(m, cfg, alt, 411009 + int(e), paired_noise=True)
                new = draw(m, cfg, ev, alt, test, t)
                log("future edit", [(j, float(abs(output[j] - new[j]).max())) for j in output])
                for j in output:
                    np.testing.assert_allclose(output[j], new[j], atol=3.0e-5, rtol=1.0e-5)
            out.update(output)
        if not smoke:
            save(n, rows=row, **out)
        if k % 8 == 0 or smoke:
            log(role, k, len(jobs), int(t), peak(), round(time.monotonic() - tic, 1))
        del d, a, out


def digit():
    from .associate import dataset

    d = dataset.dataset("train", "actor")
    cfg = torch.load(W / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)["cfg"]
    episodes = D.load_split(cfg)["train"]
    L = labels("train")
    st, _ = offsets(L, episodes)
    state = st[d["ep"].numpy()] + d["t"].numpy()
    y = torch.tensor(
        np.load(__import__("saccade.eval.s1", fromlist=["LABELS"]).LABELS / "s0_train_labels.npz")["s_body"][
            state, 2
        ].astype(int)
    )
    x = torch.cat([d["p"][:, 65].float(), d["v"].float()], 1)
    torch.manual_seed(6405)
    f = nn.Sequential(nn.Linear(24, 96), nn.GELU(), nn.Linear(96, 10))
    opt = torch.optim.AdamW(f.parameters(), lr=0.004)
    for step in range(16):
        for g in torch.randperm(len(x)).split(512):
            loss = nn.functional.cross_entropy(f(x[g]), y[g])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    f.eval()
    save("digits", **{k: q.detach().numpy() for k, q in f.state_dict().items()})
    log("ordinary train only", len(x), float((f(x).argmax(1) == y).float().mean()))


@torch.no_grad()
def report():
    rows = load("rule_dev")["rows"]
    e, t, _, val, *_ = rows.T
    pred = nn.Sequential(nn.Linear(24, 96), nn.GELU(), nn.Linear(96, 10))
    pred.load_state_dict({k: torch.tensor(v) for k, v in load("digits").items()})

    def prob(p, v):
        return pred(torch.tensor(np.concatenate([p[..., 65, :], v], -1)).float()).softmax(-1).numpy()

    ref = []
    paired = []
    for j, row in enumerate(rows):
        x = load(f"experience_dev_{j:04}")
        np.testing.assert_array_equal(x["rows"], row)
        p, v = x["sample_p"], x["sample_v"]
        cond = np.stack([x["cue"][0, -1, 65], x["cue"][1, -1, 65]]).astype(float)
        gap = cond[1] - cond[0]
        frac = ((p[..., 65, :] - cond[0]) @ gap) / np.maximum(gap @ gap, 1.0e-9)
        ref.append(prob(x["cue"][:, -2:], x["light"][:, -2:]))
        paired.append(dict(score=prob(p, v), match=frac, cell=np.flatnonzero(x["changed"] > 1)))
    row = np.array(ref)
    truth = val[:, None, None] + np.array([[0, 1], [0, 2]])[None]
    correct = row.argmax(3) == truth
    score = np.stack([x["score"] for x in paired])
    advance = score.argmax(-1) - val[:, None, None]
    proj = np.stack([x["match"] for x in paired])
    heads = {}
    for i, name in enumerate(["one", "two", "belief", "record", "place", "history"]):
        heads[name] = {}
        for metric, z in [
            ("inc2", advance == 2),
            ("inc1", advance == 1),
            ("closer2", proj > 0.5),
            ("coefficient", proj),
            ("prob2", np.take_along_axis(score, (val + 2)[:, None, None, None], axis=3)[..., 0]),
        ]:
            x = z.mean(2)
            heads[name][metric] = se(e, x[:, i], reference=x[:, 0])
        log(name, heads[name]["inc2"], heads[name]["closer2"])
    save("rule_draw", rows=rows, reader=row, score=score, delta=advance, projection=proj)
    write(
        "law",
        dict(
            cells=[r["cell"] for r in paired],
            current=correct[:, :, 0].mean(0),
            future=correct[:, :, 1].mean(0),
            scores=heads,
        ),
    )


if __name__ == "__main__":
    if "--reader" in sys.argv:
        digit()
    elif "--report" in sys.argv:
        report()
    else:
        run(sys.argv[1], "--test" in sys.argv)

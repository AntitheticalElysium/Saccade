"""The same crop, independently sharpened in the posterior and the visual tokens."""

from context import torch, DIR, MO, E, J, ACTORS, np, TR, D, save
import sys, time
from unittest.mock import patch
import assay, panel
from policy import C


def atomic(nets, m, cfg, tape, t):
    rows = []
    mo = nets["carry"]
    complete = mo.complete

    def trace(f, replica, *rest):
        rows.append(replica)
        return complete(f, replica, *rest)

    # Each factual response is also fed through the original complete path.
    with patch.object(mo, "complete", trace):
        ref = assay.sweep(m, cfg, mo, tape, t, True)
    assert len(rows) == 2
    high, low = rows
    for k in high.codes:
        assert torch.equal(high.codes[k], low.codes[k]) and torch.equal(high.there[k], low.there[k])
    assert torch.equal(high.before, low.before)
    # Order is both low, belief alone sharp, visual stream alone sharp, both sharp.
    cross = [MO.Seen(**{**a.__dict__, "after": b.after}) for a in (low, high) for b in (low, high)]
    obs, st, _, _ = tape
    a = t // 64 * 64
    j = t - a
    f = m.denoiser.place.fields
    seq = E.Window(m, cfg, obs, st, 0, a).seen
    offered = C.Offers(nets["packed"], f, st, seq, torch.Generator(seq.row.device).manual_seed(a))
    previous = assay.pilot.slice_seen(seq, slice(0, j))
    outputs = []
    for key, actor in nets.items():
        with torch.no_grad():
            bank = offered.for_motor(actor)
            buf = actor.decide(f, previous, tuple(z[:j] for z in bank)).memory
            states = MO.each(buf, lambda z: z.expand(49, *z.shape[1:]))
            offer = tuple(z[j : j + 1].expand(49, *z.shape[1:]) for z in bank)
            results = []
            plan = None
            for branch in cross:
                response = actor.decide(f, branch, offer, states)
                if key != "late":
                    if plan is None:
                        plan = response.plan[:1].clone()
                    torch.testing.assert_close(
                        response.plan, plan.expand_as(response.plan), atol=1.0e-5, rtol=1.0e-5
                    )
                results.append(response.logits[:, 0].clone())
            output = torch.stack(results)
            assert torch.isfinite(output).all()
            if key == "early":
                torch.testing.assert_close(output, output[:1, :1].expand_as(output), atol=1.0e-5, rtol=1.0e-5)
            outputs.append(output.cpu().float().numpy())
            del bank, states, offer, buf, response, output, results
    vals = np.stack(outputs)
    delta = abs(vals[list(nets).index("carry"), [3, 0]] - ref["logits"])
    # The two supported batch layouts differ only in the prior proposal.
    # Return the discrepancy as a calibration alongside the actual effects.
    assert delta.max() < 0.25, delta.max()
    return dict(scores=vals, replay=ref["logits"], checks=np.array([delta.mean(), delta.max()]))


@torch.no_grad()
def fixture():
    import dry, check_assay
    from policy import Learners

    dry.ref()
    dev = E.DEV = J.DEV = assay.pilot.dev = torch.device("cpu")
    m, cfg = dry.sample(2)
    m.eval().requires_grad_(False)
    m.denoiser.record_read.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    nets = check_assay.actors(m, cfg, dev)
    early = Learners(m, cfg, 8, watch=(0,), kinds=("early",), device="cpu").nets["early"]
    early.load_state_dict(nets["late"].state_dict())
    early.entries = 192
    nets["early"] = early.eval().requires_grad_(False)
    _, ep, sites = next(g for g in assay.selected(cfg, "train", 18) if len(g[2]) == 2)
    data = assay.extract(m, cfg, ep, 0, sites)
    report = []
    for t in sites:
        z = atomic(nets, m, cfg, data, t)
        assert z["checks"][1] < 0.01
        l = z["scores"]
        dif = abs(l[:, 1:] - l[:, :1]).max(axis=(2, 3))
        assert dif[-1].max() < 1.0e-5
        assert np.all(dif[:-1] > 0.0)
        report.append(dict(t=t, checks=z["checks"], max_change=dif))
        print(report[-1], flush=True)
    assert not torch.cuda.is_initialized()
    save("acuity_fixture", dict(arms=list(nets), tests=report))


@torch.no_grad()
def evaluate(tag, n):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.84)
    cfg, m, agents, _ = panel.read(tag)
    nets = {k: o for k, o in agents.items() if k in ACTORS + ("early",)}
    for o in nets.values():
        o.entries = cfg["motor"]["entries"]
    folder = DIR / tag / "evidence"
    folder.mkdir(exist_ok=True)
    model = TR.file_sha256(DIR / tag / "actors.pt")
    start = time.monotonic()
    for ix, (e, ep, sites) in enumerate(assay.selected(cfg, "dev", n)):
        dst = folder / f"{ix:04d}.npz"
        if dst.is_file():
            with np.load(dst) as r:
                assert str(r["model"]) == model and e.key == str(r["id"])
            continue
        with np.load(assay.folder(tag, "dev") / dst.name) as o:
            assert str(o["uid"]) == e.key and str(o["model"]) == model
            np.testing.assert_array_equal(o["t"], sites)
            target = o["logits"]
            correct = o["label"]
            np.testing.assert_array_equal(correct, D.episode_fields(e)["actions_taken"].numpy()[sites])
        with TR.autocast(torch.device("cuda"), cfg):
            tape = assay.extract(m, cfg, ep, ix, sites)
            samples = [atomic(nets, m, cfg, tape, t) for t in sites]
            del tape
        out = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
        gap = abs(target - out["replay"])
        assert gap.max() < 0.04 and gap.mean() < 0.0005, (gap.mean(), gap.max())
        with dst.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(
                stream, **out, id=e.key, model=model, label=correct, t=sites, arms=list(nets), gap=gap.max()
            )
        dst.with_suffix(".tmp").replace(dst)
        if ix % 10 == 0 or ix == n - 1:
            print(tag, ix + 1, n, round(time.monotonic() - start, 2), out["checks"].max(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        fixture()
    else:
        evaluate(sys.argv[1], int(sys.argv[2]))

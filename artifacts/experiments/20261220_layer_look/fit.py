"""AP1 packet schedule. Same initial window scorer, bootstrap and sparse tapes across conditions."""

from tape import load, raw, RUN, ROOT, SEEDS, torch, np, save, guard
from tokens import Eye
import time, sys, gc
import yaml

CFG = yaml.safe_load((ROOT.parents[2] / "saccade/m0.yaml").read_text())["fixation"]["predictive_eye"]


def data(role):
    return torch.from_numpy(load(role, "x")), torch.from_numpy(load(role, "kv"))


def proposals(mode, seed):
    if mode not in ["intent", "control", "dummy"]:
        return None, None
    p = np.load(RUN / f"intent{seed}.npz")
    tr, dev = map(torch.tensor, (p["train"], p["dev"]))
    if mode == "control":
        return tr.mean(0).expand_as(tr), tr.mean(0).expand_as(dev)
    if mode == "dummy":
        return tr[p["train_perm"]], dev[p["dev_perm"]]
    return tr, dev


def fit(mode, seed):
    file = RUN / f"{mode}{seed}_scores.npz"
    if file.exists():
        return
    t0 = time.monotonic()
    torch.manual_seed(seed + 73091)
    head = Eye(mode)
    opt = torch.optim.AdamW(head.parameters(), lr=CFG["lr"], weight_decay=0.05)
    scene, cache = data("train")
    propensity, dev_plan = proposals(mode.removeprefix("end_"), seed)
    j = raw("train", "multi")[:, :, 0]
    np.testing.assert_allclose(j, raw("train", "outcome") + raw("train", "continuation"), atol=2e-6)
    y = torch.tensor(np.stack([j, raw("train", "visual")], -1)).float()
    rng = np.random.default_rng(seed + 111)
    ids = torch.tensor(rng.permutation(len(y))[:8176])
    ref = np.load(ROOT.parent / f"20261220_eye_decision/run/current{seed}.npz")
    assert np.array_equal(ref["order"], ids)
    anchor = ids[:608]
    base = scene[anchor].float()
    mu = base.mean((0, 1))
    sd = base.std((0, 1)).clamp_min(0.02)
    target = y[anchor]
    scale = (target - target.mean(1, keepdim=True)).square().mean((0, 1)).sqrt().clamp_min(0.00001)
    crops = torch.tensor(rng.random((473, 16, 49)).argsort(2)[:, :, :4])
    assert np.array_equal(ref["crops"], crops)

    def loss(b, loc=None):
        x = scene[b] if loc is None else scene[b[:, None], loc]
        labels = y[b] if loc is None else y[b[:, None], loc]
        target = (labels - labels.mean(1, keepdim=True)) / scale
        inp = (x.float() - mu) / sd
        pred = head(
            inp,
            None if mode == "plain" or mode.startswith("end_") else cache[b],
            None if propensity is None else propensity[b],
        )
        return (pred - pred.mean(1, keepdim=True) - target).square().mean()

    trace = []
    k = 0
    for i in range(-1, 473):
        gen = torch.Generator().manual_seed(seed if i < 0 else seed + i + 20000)
        for _ in range(CFG["bootstrap_steps"] if i < 0 else CFG["head_steps"]):
            if k % 256 == 0:
                guard()
            opt.zero_grad(set_to_none=True)
            if i == -1:
                l = loss(anchor[torch.randint(608, (32,), generator=gen)])
            else:
                ix = torch.randint(16, (16,), generator=gen)
                left = loss(ids[608 + i * 16 + ix], crops[i, ix])
                l = 0.5 * (left + loss(anchor[torch.randint(608, (16,), generator=gen)]))
            l.backward()
            g = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if k in (5, 699, 1643, 2591):
                trace.append(
                    dict(step=k + 1, loss=float(l.detach()), grad=float(g), seconds=time.monotonic() - t0)
                )
                print(mode, seed, k + 1, round(time.monotonic() - t0, 2), flush=True)
            k += 1
    assert k == 2592
    ck = dict(model=head.state_dict(), mean=mu, std=sd, scale=scale, seed=seed, mode=mode)
    torch.save(ck, RUN / f"{mode}{seed}_head.pt")
    cache = scene = None  # Drop memory maps after the final fit step.
    gc.collect()
    save(
        f"fit_{mode}{seed}",
        dict(n_params=sum(t.numel() for t in head.parameters()), trace=trace, scale=scale.tolist()),
    )
    score(head, mode, dev_plan, mu, sd, seed, file)


@torch.no_grad()
def score(head, mode, plan, mu, sd, seed, file):
    x, cache = data("dev")
    head.eval()
    tests = ["on"]
    if mode != "plain":
        tests += ["off"]
    if mode == "layer":
        tests += ["reverse", "late"]
    if mode in ("intent", "end_intent"):
        tests += ["wrong", "mean"]
    pout = {k: [] for k in tests}
    for tag in tests:
        p = plan
        if tag in ("wrong", "mean"):
            p = proposals("dummy" if tag == "wrong" else "control", seed)[1]
        for i in range(0, len(x), 48):
            s = slice(i, i + 48)
            arg = (
                "plain"
                if tag == "off"
                else "last"
                if tag == "late"
                else "reverse"
                if tag == "reverse"
                else mode
            )
            b = head((x[s].float() - mu) / sd, cache[s], None if p is None else p[s], arg)
            assert b.isfinite().all()
            pout[tag].append(b)
    tmp = file.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **{k: torch.cat(v).numpy() for k, v in pout.items()})
    tmp.replace(file)
    print("scored", mode, seed, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for seed in SEEDS:
        for mode in sys.argv[1:]:
            fit(mode, seed)
            gc.collect()

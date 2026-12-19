"""Paired question diagnostic. This module and its supervision never participate in prediction."""

import readers as R
from readers import torch, np, F, nn, Eye, Belief, Records, SEEDS, save, config, ROOT, RUN, gpu_check
import sys, time, gc, json


def pairs(d, seed):
    rng = np.random.default_rng(seed)
    a = d.act[d.ix].cpu().numpy()
    flag = a[..., None] == np.arange(17)
    count = flag.sum(1)
    last = np.where(flag, np.arange(32)[None, :, None], -1).max(1)
    side = d.y.cpu().numpy()[np.arange(len(a))[:, None], last]
    ans = []
    for i in range(len(side)):
        L = np.where((side[i] < 4) & (count[i] > 0))[0]
        H = np.where((side[i] > 4) & (count[i] > 0))[0]
        if not len(L) or not len(H):
            continue
        for c in rng.permutation([rng.choice(L), rng.choice(H)]):
            ans.append((i, c, last[i, c], count[i, c], int(side[i, c] > 4)))
    v = np.array(ans)
    assert np.array_equal(v[::2, 0], v[1::2, 0]) and (v[::2, 4] != v[1::2, 4]).all()
    assert (a[v[:, 0], v[:, 2]] == v[:, 1]).all()
    return torch.tensor(v, device="cuda").T


base = R.attend


def with_extra(layer, q, k, v, empty, ok, code, mode):
    if not layer.variant.startswith(("separate", "tied", "paired")):
        return base(layer, q, k, v, empty, ok, code, mode)
    d = q.shape[-1]
    # Same angular normalization. Distinct learned bilinear factors for command identity.
    q = F.normalize(q.float(), dim=-1) * d**0.5
    k = F.normalize(k.float(), dim=-1) * d**0.5
    tt = layer.time(R.timing(torch.arange(36, 4, -1, device=q.device).float())[None]).float().view(1, 32, 4, d)
    log = (q[:, None] * (k + tt)).sum(-1) / d**0.5
    width = layer.Q.embedding_dim // 4
    add = (layer.Q(layer.tag)[:, None] * layer.K(layer.events)).view(*k.shape[:3], width).sum(-1) / width**0.5
    # Route with exactly the same normalizer after replacing Q.K/sqrt(d) by the sum above.
    fake_q = torch.ones_like(q[:, :, :1])
    return base(layer, fake_q, (log + add)[..., None], v, empty, ok, code, mode)


def train(tr, te, ct, cv, arm, seed, smoke):
    torch.manual_seed(seed)
    m = (Eye if tr.eye else Belief)(arm)
    m.cue = nn.Embedding(17, 64 if tr.eye else 128)
    if arm.startswith(("separate", "tied", "paired")):
        m.Q = nn.Embedding(17, 128 if "wide" in arm else 32)
        m.K = nn.Embedding(17, 128 if "wide" in arm else 32)
        if arm.startswith("tied"):
            m.K = m.Q
        if arm.startswith("paired"):
            m.K.weight.data.copy_(m.Q.weight.data)
        if "scale" in arm:
            factor = (0.5 if "wide" in arm else 2.0) ** 0.5
            with torch.no_grad():
                m.Q.weight.mul_(factor)
                m.K.weight.mul_(factor)
        m.time = nn.Linear(32, 4 * (16 if tr.eye else 32), bias=False)
        nn.init.zeros_(m.time.weight)
    m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)

    def call(d, c, ii, mode):
        row, cue, at, _, label = c[:, ii]
        x, h = d.inputs(row)
        if arm.startswith("match"):
            ok = d.act[d.ix[row]] == cue[:, None]
            n = ok.sum(1)
            order = (~ok).long().argsort(dim=1, stable=True)
            rows = torch.arange(len(row), device="cuda")
            assert torch.equal(order[rows, n - 1], at)
            if mode == "wrong":
                # Rotate strictly within the real candidate set. A singleton has no alternative.
                j = torch.arange(order.size(1), device="cuda")[None]
                roll = torch.where(j < n[:, None], (j + n[:, None] // 2) % n[:, None], j)
                order = order.gather(1, roll)
                mode = "on"
            a, b, info, mask = h
            h = tuple(v[rows[:, None], order] for v in [a, b, info, ok])
            at = n - 1
        if arm == "supplied":
            pos = (at + 16) % 32 if mode == "wrong" else at
            h = tuple(v[torch.arange(len(row), device="cuda"), pos][:, None] for v in h)
            if mode == "wrong":
                mode = "on"
        if arm.startswith(("separate", "tied", "paired")):
            m.tag = cue
            m.events = d.act[d.ix[row]]
        with torch.autocast("cuda", torch.bfloat16):
            o, w, *_ = m(x, h, mode, True, cue=cue)
        if d.eye:
            y = o[:, :, 0].float().view(-1, 7, 7).mean(1)
            y = y[:, -3:].mean(1) - y[:, :3].mean(1)
        else:
            y = o.float()
        mass = w[torch.arange(len(ii), device="cuda"), at if arm != "supplied" else 0]
        return y, mass

    for epoch in range(1 if smoke else 12):
        order = torch.randperm(ct.shape[1], generator=torch.Generator().manual_seed(seed * 400 + epoch)).cuda()
        for ii in (order[:192] if smoke else order).split(128):
            y, _ = call(tr, ct, ii, "on")
            loss = F.binary_cross_entropy_with_logits(y, ct[-1, ii].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    p = {}
    summary = {}
    with torch.no_grad():
        m.eval()
        for mode in ["on", "wrong", "deny"]:
            y, mass = map(
                torch.cat,
                zip(*[call(te, cv, ids, mode) for ids in torch.arange(cv.size(1), device="cuda").split(128)]),
            )
            ok = (y > 0) == cv[-1].bool()
            d = {"accuracy": float(ok.float().mean()), "both": float(ok.view(-1, 2).all(1).float().mean())}
            for key, sel in [("unique", cv[3] == 1), ("repeated", cv[3] > 1), ("older", cv[2] < 16)]:
                d[key] = float(ok[sel].float().mean())
            summary[mode] = d
            p[mode] = y.cpu().numpy()
            if mode == "on":
                p["mass"] = mass.cpu().numpy()
                d["peak"] = float(mass.amax(1).mean())
                d["base"] = float((1 / cv[3].float()).mean())
        assert torch.equal(torch.tensor(p["deny"][::2]), torch.tensor(p["deny"][1::2]))
    return summary, p


def main(who, smoke):
    config()
    tic = time.monotonic()
    eye = who == "eye"
    tr, te = Records("train", eye), Records("dev", eye)
    ct, cv = pairs(tr, 41415), pairs(te, 81819)
    R.attend = with_extra
    file = "cue_" + who
    path = ROOT / (file + ".json")
    out = json.loads(path.read_text()) if path.exists() else {}
    arms = ["base", "normclock", "separate", "supplied"]
    if "--aligned" in sys.argv:
        arms = (
            ["matchmod", "normclockmod", "separatemod", "tiedmod", "pairedmod"]
            if eye
            else ["match", "tied", "paired"]
        )
    if "--wide" in sys.argv:
        arms = [] if eye else ["separatewide", "pairedwide"]
    if "--scale" in sys.argv:
        arms = [] if eye else ["separatescale", "pairedscale", "pairedwidescale"]
    for arm in arms:
        for seed in SEEDS[:1] if smoke else SEEDS:
            name = f"cue_{who}_{arm}_{seed}"
            if name in out and not smoke:
                continue
            gpu_check()
            d, z = train(tr, te, ct, cv, arm, seed, smoke)
            print(
                name,
                cv.shape[1],
                round(d["on"]["accuracy"], 4),
                round(d["on"]["both"], 4),
                round(d["wrong"]["accuracy"], 4),
                round(time.monotonic() - tic, 1),
                flush=True,
            )
            if not smoke:
                np.savez_compressed(
                    RUN / f"{name}.npz", trials=cv.cpu().numpy(), game=te.games[cv[0].cpu().numpy()], **z
                )
                out[name] = dict(**d, n=cv.shape[1], train=ct.shape[1], arm=arm, seed=seed)
                save(file, out)


if __name__ == "__main__":
    for who in ["eye", "mamba"]:
        main(who, "--smoke" in sys.argv)
        gc.collect()
        torch.cuda.empty_cache()

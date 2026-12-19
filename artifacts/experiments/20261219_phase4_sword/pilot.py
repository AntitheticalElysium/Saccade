"""AP1 continuation. Private, detached reconstruction contexts. Only real frames update the carry."""

from pathlib import Path
import torch, numpy as np, time, json, copy, sys
from types import SimpleNamespace as NS
from saccade import data as D, model as M, train as T, chooser as C

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
OLD = ROOT.parent / "20261219_phase4"
sys.path.insert(0, str(OLD))
from fresh import gpu_check

CK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
TAPE = ROOT.parent / "20261216_aw1_readouts/run/tape.npz"
DEV = torch.device("cuda")
B, L, P, COUNT = 4, 64, 8, 256
SEED = 191219


def save(path, obj):
    path = ROOT / path
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def configure():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.76)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)


def load(name=None, train=False):
    ck = torch.load(CK, weights_only=False, map_location="cpu", mmap=True)
    assert ck["state"]["update"] == 15625
    cfg = copy.deepcopy(ck["cfg"])
    cfg["data"]["streams"] = B
    m = M.M0(cfg).to(DEV)
    m.load_state_dict(
        ck["model"]
        if name is None
        else torch.load(RUN / (name + ".pt"), map_location="cpu", weights_only=False, mmap=True)["weights"]
    )
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    m.requires_grad_(train)
    m.perception.requires_grad_(False)
    m.train(train)
    m.perception.eval()
    return m, cfg, ck


class Real(D.Streams):
    def __init__(self, cfg):
        self.book = {}
        episodes = D.load_split(cfg)["train"]
        super().__init__(episodes, B, P, seed=SEED, sensor=cfg["memory"]["sensor"])
        d = np.load(TAPE)
        self.off = d["offset"]
        self.centre = C.CENTRES.numpy()
        self.windows = d["window"]
        assert len(self.off) == len(episodes) and self.off.min() >= 0

    def _pull(self):
        e, i = super()._pull()
        self.book[i] = e
        return e, i

    def draw(self):
        d = self.next(L)
        for uid in np.unique(d["episode"][d["valid"]]):
            use = d["episode"] == uid
            e = self.book[uid]
            d["fixation"][use] = self.centre[self.windows[self.off[e] + d["ts"][use]]]
        return d


def initial(m, b=B):
    return NS(
        carry=m.belief.initial(b, DEV),
        cache=torch.zeros(b, P + 1, 256, device=DEV),
        record=T.initial_record(m, b, P, DEV),
        place=m.denoiser.place.empty(b, P, DEV),
    )


def subset(state, r):
    return NS(
        carry=M.carry_rows(state.carry, r),
        cache=state.cache[r],
        record=state.record[r],
        place={k: v[r] for k, v in state.place.items()},
    )


def real(m, d, st, k, boot, idx):
    # The first call is the student, followed by no-grad teachers and checkpoint recomputations.
    cap = []

    def tap(net, args, output):
        if not cap:
            cap.append(tuple(z[idx, P:].detach().float().clamp(-3, 3) for z in output))

    hook = m.denoiser.register_forward_hook(tap)
    try:
        out = T.p1_losses(
            m, d, st.carry, st.cache, None, m.cfg, boot, 15625 + k, None, st.record, None, st.place
        )
    finally:
        hook.remove()
    assert len(cap) == 1
    return out, cap[0]


def window(d, k):
    # One scored target per group. Its observation is never substituted.
    rng = np.random.default_rng([SEED, k, 21])
    count = 1 + min(7, (k * 8) // (COUNT // 2))
    width = 1 if k < COUNT // 4 else 4
    active = set(rng.permutation(8)[:count])
    write = np.zeros(L, bool)
    judge = np.zeros(L, bool)
    for j in range(8):
        end = 8 * j + int(rng.integers(5, 8))
        if d["first"][0, P + end - width : P + end + 1].any():
            continue
        judge[end] = True
        if j in active:
            write[end - width : end] = True
    assert not (write & judge).any() and judge.any()
    return torch.tensor(write, device=DEV), torch.tensor(judge, device=DEV)


def private(m, d, st, pred, w, score, seed, debug=None):
    v = T.tensors(d, DEV)
    fix = v["fixation"]
    first = v["first"]
    cfg = m.cfg
    with T.autocast(DEV, cfg):
        p = m.perception(v["frames"], fix)
        parts = tuple(
            torch.where(w.view(1, -1, *([1] * (a.ndim - 2))), b[None].to(a.dtype), a[:, P:])
            for a, b in zip(p.parts(), pred)
        )
        pc = M.Percept(*parts, fix[:, P:])
        xs = tuple(torch.cat([a[:, :P], b], 1) for a, b in zip(p.parts(), parts))
        before, after = m.record.scan(m.record.input(*[xs[0], xs[1], fix]), first, st.record)
        emb = m.belief.percept_embed(pc, after[:, P:])
        tok = m.belief.tokens(emb, *(v[k][:, P:] for k in ("reward", "terminated", "action")))
        y, _ = m.belief(tok, st.carry, first[:, P:].long().cumsum(1).repeat_interleave(2, 1))
        pri = torch.cat([st.cache.to(y.dtype), y[:, 1::2][:, :-1]], 1) * (~first)[..., None]
        mem = (m.belief.memory(pri), before)
        r = m.denoiser.place.run(st.place, v["position"], v["ts"], fix, v["episode"], v["valid"], P)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        boot = torch.zeros(1, device=DEV, dtype=torch.bool)
        shape = v["valid"].shape
        levels = [M.shortcut_levels(shape, 8, boot, DEV, gen) for i in range(2)]
        noise = tuple(torch.randn(t.shape, dtype=t.dtype, device=DEV, generator=gen) for t in xs)
        loss = M.shortcut_loss(
            m.denoiser,
            xs,
            v["prev_action"],
            mem,
            fix,
            v["episode"],
            v["valid"],
            cfg["edm"]["shortcut"],
            boot,
            True,
            levels,
            noise,
            place=r,
            pos=v["position"],
        )
        if debug is not None:
            debug.update(
                loss=loss.detach().clone(),
                prior=pri.detach().float(),
                record=before.detach(),
                reads=torch.stack([v.detach() for v in r.reads.values()]),
                targets=tuple(z[:, P:][:, score] for z in xs),
            )
    return loss[:, P:][:, score].mean()


@torch.no_grad()
def check(m, d, st, pred, score):
    # Force the very same inputs and random numbers, then intervene at an unscored history time.
    w = torch.zeros(L, dtype=torch.bool, device=DEV)
    w[4:8] = True
    mask = w.clone().fill_(False)
    mask[8::8] = True
    a, b, c, e = {}, {}, {}, {}
    seed = 44997
    ua = private(m, d, st, pred, w & False, mask, seed, a)
    ub = private(m, d, st, tuple(z + 1 for z in pred), w & False, mask, seed, b)
    assert torch.equal(ua, ub)
    private(m, d, st, pred, w, mask, seed, c)
    last = w.clone()
    last[59:62] = True
    private(m, d, st, pred, last, mask, seed, e)
    for k in ("loss", "prior", "record"):
        assert torch.equal(a[k][:, : P + 4], c[k][:, : P + 4]) and torch.equal(
            c[k][:, : P + 59], e[k][:, : P + 59]
        ), k
    for o, q in zip(a["targets"], c["targets"]):
        assert torch.equal(o, q)
    changes = {k: float((a[k] - c[k]).abs().max()) for k in ("loss", "prior", "record", "reads")}
    assert min(changes[k] for k in ["loss", "prior", "record"]) > 0
    return changes


def run(arm):
    smoke = arm == "smoke"
    assert arm in ["sword", "real", "smoke"]
    configure()
    m, cfg, ck = load(train=True)
    streams = Real(cfg)
    op = cfg["optimizer"]
    opt = torch.optim.AdamW(m.param_groups(), lr=op["lr"], betas=tuple(op["betas"]), eps=op["eps"])
    opt.load_state_dict(ck["opt"])
    for g in opt.param_groups:
        g["lr"] = 1e-5 * g["lr_scale"]
    st = initial(m)
    logs = []
    header = {}
    for k in range(3 if smoke else COUNT):
        if k % 24 == 0:
            gpu_check()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        d = streams.draw()
        boot = T.bootstrap_rows(cfg, SEED, 15625 + k)
        idx = int(np.flatnonzero(~boot)[k % 3])
        assert not boot[idx]
        r = [idx]
        single = D.select(d, r)
        w, score = window(single, k)
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(SEED + k * 191)
        out, cache = real(m, d, st, k, boot, idx)
        terms = out[0]
        groups = T.groups(terms)
        total = m.harmoniser(groups) + terms["noise"]
        scale = m.harmoniser.log_sigma[0].exp().detach().clone()
        total.backward()
        base = float(groups["G1"].detach())
        torch.cuda.synchronize()
        mid = time.monotonic()
        if smoke and k == 0:
            header["smoke"] = check(m, single, subset(st, r), cache, score)
            print(header, flush=True)
        sub = private(
            m, single, subset(st, r), cache, w if arm != "real" else w & False, score, SEED + 100000 + k
        )
        ((0.25 * sub) / scale).backward()
        torch.cuda.synchronize()
        end = time.monotonic()
        # Only the true pass persists. The changed context's write state is discarded.
        M.carry_put(st.carry, list(range(B)), out[1])
        st.cache = out[2].detach()
        st.record = out[3].detach()
        st.place = {q: v.detach() for q, v in out[4].items()}
        assert not any(p.grad is not None for p in m.perception.parameters())
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), op["grad_clip"], error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        logs.append(
            dict(
                k=k + 1,
                g1=base,
                loss=float(total.detach()),
                extra=float(sub.detach()),
                grad=float(gn),
                scored=int(score.sum()),
                eligible=int(w.sum()),
                updated=int(w.sum()) if arm != "real" else 0,
                first=int(d["first"].sum()),
                time=time.monotonic() - t0,
                base=mid - t0,
                added=end - mid,
                peak=torch.cuda.max_memory_allocated() / 2**30,
            )
        )
        if k < 3 or k % 16 == 15:
            print(arm, logs[-1], flush=True)
        if k % 32 == 31 or smoke:
            save(f"{arm}.json", dict(header=header, updates=logs))
        del out, cache, terms, groups, total, sub
    if not smoke:
        T.atomic_checkpoint(
            dict(weights=m.state_dict(), updates=COUNT, arm=arm, step=15625 + COUNT), RUN / (arm + ".pt")
        )


if __name__ == "__main__":
    run(sys.argv[1])

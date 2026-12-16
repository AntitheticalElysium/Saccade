"""Unrestricted real Classic interactions. Only sensory observations, reward, odometry and previous actions enter."""

from .core import (
    W,
    D,
    M,
    T,
    np,
    torch,
    OLD,
    sys,
    time,
    RUN,
    read,
    write,
    save,
    log,
    restore,
    measure,
    cat,
    guard,
)
from .motor import rebuild, SEEDS
from .dataset import dataset
from saccade.eval.ap1 import Evaluation, sample_fixation
import jax
import jax.numpy as jnp

DEV = "cuda"
H = 256
SIZE = 16


def rng(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


class History:
    """Rolling address index with exact delayed reads. Stored sensory values are experimental controls."""

    def __init__(self, m, n, key):
        g = restore("camera")
        self.offset, self.cells, self.query = [
            torch.tensor(g[k], device=DEV) for k in ["offset", "cells", "delta"]
        ]
        self.key = key
        self.m = m.denoiser.place
        self.lag = 1 if key == "new" else self.m.window + 1
        self.n = n
        self.b = torch.arange(n, device=DEV)[:, None]
        self.pad = (H + 1) * int(abs(g["steps"]).max()) + int(abs(g["delta"]).max()) + 1
        self.side = 2 * self.pad
        self.table = torch.full((n, self.side**2), -1, dtype=torch.long, device=DEV)
        self.observed = torch.zeros(n, H, len(self.cells), 16, dtype=torch.float16, device=DEV)
        self.poses = torch.zeros(n, H, 2, dtype=torch.long, device=DEV)
        self.cnt = torch.zeros(n, H, len(self.cells), device=DEV)
        if key == "mean":
            self.observed = self.observed.float()

    def index(self, cell):
        return (cell[..., 0] + self.pad) * self.side + (cell[..., 1] + self.pad)

    def read(self, t, pos, p, bank):
        self.observed[:, t] = p[:, self.cells].half()
        self.poses[:, t] = pos
        C = len(self.cells)
        if t >= self.lag:
            earlier = t - self.lag
            slots = self.index(self.poses[:, earlier, None] + self.offset)
            origin = self.table[self.b, slots]
            ids = earlier * C + torch.arange(C, device=DEV)[None]
            if self.key == "mean":
                src = origin.clamp_min(0)
                self.observed[:, earlier] += (
                    self.observed[self.b, src // C, src % C] * (origin >= 0)[..., None]
                )
                self.cnt[:, earlier] = self.cnt[self.b, src // C, src % C] * (origin >= 0) + 1
            if self.key == "first":
                ids = torch.where(origin < 0, ids, origin)
            self.table[self.b, slots] = ids
        prior = self.table[self.b, self.index(pos[:, None] + self.query)]
        valid = prior >= 0
        when = prior.clamp_min(0) // C
        k = prior.clamp_min(0) % C
        clock = torch.where(valid, when, -1)
        if self.key == "store":
            phase = self.m.location.phase(self.poses[self.b, when])
            pieces = []
            # All four real AP1 stores, frozen at the current physical instant.
            for s in range(len(self.m.stores)):
                q = self.m.feature(s, phase)
                vals = torch.bmm(q, bank.W[:, s].transpose(1, 2)).unflatten(-1, (M.SLOTS, self.m.c))
                pieces.append(
                    vals.gather(2, self.cells[k][..., None, None].expand(-1, -1, 1, self.m.c)).squeeze(2)
                )
            value = torch.cat(pieces, -1)
        else:
            value = self.observed[self.b, when, k]
            if self.key == "mean":
                value = value / self.cnt[self.b, when, k].clamp_min(1)[..., None]
        label = dict(first="first_time", new="new_time").get(self.key, "old_time")
        return {label: clock, self.key: torch.where(valid[..., None], value, 0.0).half()}


class Trial:
    def __init__(self, m, eye, n, key):
        self.model = m
        self.eye = eye
        self.n = n
        self.record = m.record.zero(n, DEV)
        self.carry = m.belief.initial(n, DEV)
        self.cache = m.denoiser.new_cache()
        self.bank = M.PlaceStream(m.denoiser.place, n, DEV)
        self.uid = torch.arange(1, n + 1, device=DEV)[:, None]
        self.pos = torch.zeros(n, 1, 2, device=DEV, dtype=torch.long)
        self.pred = torch.zeros(n, 1, 256, device=DEV)
        self.history = History(m, n, key)
        self.past = torch.full((n, 8), -1, dtype=torch.long, device=DEV)

    def acquire(self, frame, r, dead, delta, t, seed, forced=None):
        b = self.model.belief
        n = self.n
        self.pos = self.pos + delta[:, None]
        p, v = self.model.perception.periphery(frame[:, None])
        prev = self.past[:, -1:]
        mem = (b.memory(self.pred), self.record[:, None])
        if forced is None:
            g = rng(seed)
            pc, vc = M.context_noise((p, v), self.eye.context / self.model.denoiser.k_max, g)
            fix = sample_fixation(
                self.eye,
                pc,
                vc,
                prev,
                mem,
                torch.rand((n, 1), device=DEV, dtype=torch.float64, generator=g),
                self.pos,
            )
        else:
            fix = forced[:, None]
        sharp = self.model.perception.sharp(M.crop(frame[:, None], fix).flatten(0, 1))[:, None]
        ob = M.Percept(p, sharp, v, fix)
        self.bank.read(self.pos, torch.full_like(self.uid, t), self.uid, fix)
        self.cache = M.context_pass(
            self.model.denoiser,
            ob.parts(),
            prev,
            mem,
            fix,
            self.cache,
            self.model.cfg,
            rng(seed + 1),
            place=self.bank,
            pos=self.pos,
        )
        rec = self.model.record.scan(p, torch.zeros(n, 1, device=DEV, dtype=torch.bool), self.record)[1]
        self.record = rec[:, 0]
        self.token = b.tokens(b.percept_embed(ob, rec), r[:, None], dead[:, None], prev.clamp_min(0))[:, :1]
        uncommitted = b(self.token, self.carry)[0][:, 0]
        fields = dict(
            t=torch.full((n,), t, device=DEV),
            p=p[:, 0].half(),
            g=sharp[:, 0].half(),
            v=v[:, 0].half(),
            fix=fix[:, 0].half(),
            b=uncommitted.half(),
            rec=b.record_in[0](self.record).half(),
            past=self.past,
        )
        fields.update(self.history.read(t, self.pos[:, 0], p[:, 0], self.bank))
        return fields

    def issue(self, a):
        b = self.model.belief
        x, self.carry = b(torch.cat([self.token, b.action(a[:, None])], 1), self.carry)
        self.pred = x[:, 1:2]
        self.past = torch.cat((self.past[:, 1:], a[:, None]), 1)


def sim():
    env, params, reset, _, render = D.RP.env_and_render()

    def init(k):
        s = reset(k)[1]
        return s, render(s)

    def one(key, s, cmd):
        _, u, r, dead, _ = env.step(key, s, cmd, params)
        return u, render(u), r, dead, u.player_position - s.player_position, u.achievements

    return jax.jit(jax.vmap(init)), jax.jit(jax.vmap(one))


def world():
    m, cfg, splits = OLD.make(DEV)
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)
    eye = Evaluation(ck, RUN / "unused", True, torch.device(DEV)).rollout(m)
    return m, eye, splits["dev"]


def heads():
    sel = read("motor_lock")
    names = ["sight", sel["sight"], sel["memory"]]
    buddy = "sight:goal" if sel["memory"].endswith((":goal", ":aux")) else "sight"
    names = list(dict.fromkeys(["sight", sel["sight"], sel["memory"], buddy]))
    return {k: [rebuild(k, s, DEV) for s in SEEDS] for k in names}, sel


def mean(head, x, condition):
    ix = torch.arange(len(x["p"]), device=DEV)
    return torch.stack([m(x, ix, condition)[0][:, 0].softmax(1) for m in head]).mean(0)


@torch.no_grad()
def parity():
    m, eye, eps = world()
    nets, sel = heads()
    actor = dataset("dev", "actor")
    ids = torch.unique(actor["ep"][actor["t"] >= 190])[:6].numpy()
    n = len(ids)
    T0 = 160
    tp = np.load(W / "s1/results.samples.npz")["gaze_history"]
    offset = D.frame_offsets(eps)
    req = [[(int(e), lane + 1, t, *tp[offset[e] + t]) for t in range(T0)] for lane, e in enumerate(ids)]
    c = T.tensors(D.gather(eps, req, sensor=m.cfg["memory"]["sensor"]), DEV)
    key = sel["memory"].split(":")[0]
    trial = Trial(m, eye, n, key)
    other = {k: History(m, n, k) for k in ["new", "store", "first", "old", "mean"] if k != key}
    samples = []
    index = {(int(e), int(t)): i for i, (e, t) in enumerate(zip(actor["ep"], actor["t"])) if int(e) in ids}
    for t in range(T0):
        diff = c["position"][:, t] - c["position"][:, max(0, t - 1)]
        p = trial.acquire(
            c["frames"][:, t],
            c["reward"][:, t],
            c["terminated"][:, t],
            diff,
            t,
            531266 + t,
            c["fixation"][:, t],
        )
        for k, h in other.items():
            p.update(h.read(t, trial.pos[:, 0], p["p"], trial.bank))
        rows = [(i, index[(e, t)]) for i, e in enumerate(ids) if (e, t) in index]
        if rows:
            i, j = map(list, zip(*rows))
            prev = {k: actor[k][j].to(DEV) for k in p}
            now = {k: v[i] for k, v in p.items()}
            metrics = {}
            for k, v in prev.items():
                if k in ["t", "past", "new_time", "old_time", "first_time", "fix"]:
                    torch.testing.assert_close(v.long(), now[k].long())
                else:
                    metrics[k] = torch.sqrt(((v.float() - now[k].float()) ** 2).mean()).item()
            for name, agents in nets.items():
                delta = abs(mean(agents, now, "full") - mean(agents, prev, "full"))
                metrics["tv_" + name] = float(delta.sum(1).mean() / 2)
            samples.append(metrics)
        trial.issue(c["action"][:, t])
    report = {
        k: [float(np.mean([s[k] for s in samples])), float(max(s[k] for s in samples))] for k in samples[0]
    }
    log(report)
    assert all(v[0] < 0.035 for k, v in report.items() if k.startswith("tv"))
    write("live_parity", report)


@torch.no_grad()
def run(check=False, replan=False, supplement=False, cross=False, replicate=False, ablate=False):
    m, eye, ep = world()
    nets, sel = heads()
    names = dict(
        reference=(sel["sight"], "full"),
        memory=(sel["memory"], "full"),
        empty=(sel["memory"], "empty"),
        wrong=(sel["memory"], "wrong"),
    )
    companion = "sight:goal" if sel["memory"].endswith((":goal", ":aux")) else "sight"
    if companion != sel["sight"]:
        names["matched"] = (companion, "full")
    if replan:
        from . import sweep

        gate = read("free")["results"]
        assert any(gate[tag]["store:forecast_detach"]["value"]["ci95"][0] > 0 for tag in ("p", "q"))
        names = {
            "direct": ("sight", "full"),
            "reference": ("sight:forecast_detach", "full"),
            "memory": ("store:forecast_detach", "full"),
        }
        proposer = rebuild("sight", SEEDS[0], DEV)
        scores = {k: [sweep.rebuild(k, s, "p", DEV) for s in SEEDS] for k, _ in names.values() if ":" in k}
        if check:
            names["repeat"] = names["memory"]
    if check and not replan:
        names = {"reference": names["reference"], "memory": names["memory"], "repeat": names["memory"]}
    key = "store" if replan else sel["memory"].split(":")[0]
    name = "planning" if replan else "policy"
    if supplement:
        assert sel["memory"] == "store:aux" and not replan and not check
        name = "sensory"
        names = {"matched": ("sight:aux", "full")}
        nets["sight:aux"] = [rebuild("sight:aux", s, DEV) for s in SEEDS]
    offset = 0
    if cross or replicate:
        assert not any((replan, supplement, check))
        name = "replica" if replicate else "factor"
        names = {"guided": ("store:goal", "full")}
        nets["store:goal"] = [rebuild("store:goal", s, DEV) for s in SEEDS]
        if replicate:
            offset = 320
            nets["sight:aux"] = [rebuild("sight:aux", s, DEV) for s in SEEDS]
            names.update(
                reference=("sight:goal", "full"), memory=("store:aux", "full"), matched=("sight:aux", "full")
            )
    if ablate:
        assert replicate
        name = "intervene"
        names = {"reference": ("sight:goal", "full"), "guided": ("store:goal", "full")}
        for model_name in ["sight:goal", "store:goal"]:
            for policy in nets[model_name]:
                assert policy.mode == "goal"
                policy.mode = "aux"
    assert key == "store" or not ablate
    prefix_check = "--prefix" in sys.argv
    order = np.random.default_rng(17026).permutation(len(ep))[offset : offset + 320]
    init, tick = sim()
    n = SIZE
    steps = 12 if check else 64 if replicate else H
    for g in range(0, len(order), n):
        stub = f"{name}{g:04d}"
        if not check and not prefix_check and (RUN / (stub + ".npz")).exists():
            continue
        guard()
        tic = time.monotonic()
        games = order[g : g + n]
        reset = jnp.stack([D.RP._slot_keys(ep[e].shard, ep[e].slot)[0] for e in games])
        s0, frame = init(reset)
        for j, e in enumerate(games):
            pixels = D.frames_of(ep[e], 0, 0)[0]
            np.testing.assert_allclose(frame[j], pixels, rtol=0, atol=1)
        first = torch.as_tensor(
            D.fixation_prior(np.random.default_rng(195102 + g + offset), (n,)), device=DEV
        )
        keys = jax.random.split(jax.random.PRNGKey(219011 + g + offset), steps * n).reshape(steps, n, 2)
        noise = (
            -torch.empty((steps, n, 17), device=DEV)
            .exponential_(1.0, generator=rng(620124 + g + offset))
            .log()
        )
        record = dict(ep=games)
        if replan:
            gumbel = (
                -torch.empty((steps, n, 8, 5, 17), device=DEV)
                .exponential_(1.0, generator=rng(431172 + g))
                .log()
            )
            ix = torch.arange(n, device=DEV)

        for role, (candidate, ctl) in names.items():
            trial = Trial(m, eye, n, key)
            state = s0
            x = torch.tensor(np.asarray(frame), device=DEV)
            reward = torch.zeros(n, device=DEV)
            dead = reward.bool()
            delta = torch.zeros(n, 2, dtype=torch.long, device=DEV)
            results = []
            alive = ~dead
            for t in range(steps):
                d = trial.acquire(
                    x,
                    reward,
                    dead,
                    delta,
                    t,
                    1119014 + 1000 * (g + offset) + 3 * t,
                    first if t == 0 else None,
                )
                if replan:
                    logits = proposer(d, ix)[0]
                    pi = logits[:, 0].softmax(-1)
                    proposals = (logits[:, None, :5] + gumbel[t]).argmax(-1)
                    if candidate == "sight":
                        pick = torch.zeros_like(ix)
                    else:
                        values = torch.stack(
                            [member(d, ix, proposals)[0] for member in scores[candidate]]
                        ).mean(0)
                        assert torch.isfinite(values).all()
                        pick = values.argmax(-1)
                    cmd = proposals[ix, pick, 0]
                else:
                    pi = mean(nets[candidate], d, ctl)
                    cmd = (pi.log() + noise[t]).argmax(1)
                assert torch.isfinite(pi).all()
                trial.issue(cmd)
                state, img, r, end, dy, ach = tick(keys[t], state, jnp.asarray(cmd.cpu().numpy(), jnp.int32))
                x, reward, dead, delta = [torch.as_tensor(np.array(y), device=DEV) for y in (img, r, end, dy)]
                alive &= ~dead
                results.append(
                    (
                        cmd.cpu().numpy(),
                        reward.cpu().numpy(),
                        dead.cpu().numpy(),
                        delta.cpu().numpy(),
                        np.asarray(ach),
                        d["fix"].cpu().numpy().astype("i1"),
                        pi.half().cpu().numpy(),
                    )
                )
                if not alive.any():
                    break
            for label, col in zip(("act", "reward", "death", "step", "ach", "fix", "prob"), zip(*results)):
                arr = np.stack(col, 1)
                if len(results) < steps:
                    arr = np.pad(arr, [(0, 0), (0, steps - len(results))] + [(0, 0)] * (arr.ndim - 2))
                record[role + "_" + label] = arr
                if role == "repeat":
                    np.testing.assert_array_equal(arr, record["memory_" + label])
            del trial
        if prefix_check:
            assert replicate and g == 0 and not ablate
            previous = restore(stub)
            for k, v in record.items():
                np.testing.assert_array_equal(v, previous[k])
            log("all", len(record), "arrays matched")
            return
        if not check:
            save(stub, **record)
        log(g, round(time.monotonic() - tic, 2), torch.cuda.max_memory_allocated() / 2**30)
        if check:
            return
    if supplement or cross or replicate:
        return
    report(name)


def report(name="policy"):
    z = cat([restore(f"{name}{t:04d}") for t in range(0, 320, SIZE)])
    e = z["ep"]
    assert len(set(e)) == 320
    vals = {}
    for k in ["reference", "memory", "empty", "wrong", "matched", "direct"]:
        if k + "_reward" not in z:
            continue
        dead = z[k + "_death"]
        live = (dead.cumsum(1) - dead) == 0
        a = z[k + "_ach"][np.arange(len(e)), live.sum(1) - 1]
        r = z[k + "_reward"] * live
        rew = r * 0.997 ** np.arange(H)
        vals[k] = dict(
            total=rew.sum(1),
            rewards=r.sum(1),
            survival=live.sum(1),
            death=dead.any(1),
            unique=a.sum(1),
            early=rew[:, :64].sum(1),
            through128=rew[:, :128].sum(1),
            later=rew[:, 128:].sum(1),
            travel=(z[k + "_step"].any(-1) & live).sum(1),
            hit=(r > 0.49).sum(1),
            loss=np.minimum(r, 0).sum(1),
            explored=np.array(
                [
                    len(np.unique(row.cumsum(0), axis=0))
                    for row in [s[:j] for s, j in zip(z[k + "_step"], live.sum(1))]
                ]
            ),
        )
        for c in range(a.shape[1]):
            vals[k]["event_" + str(c)] = a[:, c]
    out = {}
    for k in vals:
        out[k] = {j: measure(e, v, y=vals[k][j]) for j, v in vals["memory"].items()}
        log(k, out[k]["total"], out[k]["unique"])
    write(name, out)
    save(name, **z)


if __name__ == "__main__":
    if "--ablate" in sys.argv:
        run(replicate=True, ablate=True)
    elif "--cross" in sys.argv:
        run(cross=True)
    elif "--replicate" in sys.argv:
        run(replicate=True)
    elif "--match" in sys.argv:
        run(supplement=True)
    elif "--parity" in sys.argv:
        parity()
    elif "--report" in sys.argv:
        report("planning" if "--replan" in sys.argv else "policy")
    else:
        run("--check" in sys.argv, "--replan" in sys.argv)

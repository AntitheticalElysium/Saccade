"""A frozen factual world. All policies have their own state but encounter the same trajectory and offers."""

from context import M, MO, TR, D, torch, WORLD, HERE, F, frozen
from stream import CONFIG, Motor
import copy, json, time, math, hashlib


def autocast():
    return torch.autocast("cuda", torch.bfloat16)


class Stream:
    def __init__(self, m, cfg, eps, n, seed):
        self.m = m
        self.cfg = copy.deepcopy(cfg)
        self.cfg["data"]["streams"] = n
        self.P = P = cfg["data"]["context_prefix"]
        self.dev = torch.device("cuda")
        self.tape = TR.WA.Lessons(eps, n, P, seed, sensor=cfg["memory"].get("sensor"), corpora=cfg["data"]["corpora"])
        self.carry = m.belief.initial(n, self.dev)
        self.cache = torch.zeros(n, P + 1, cfg["belief"]["width"], device=self.dev)
        self.record = m.record.zero(n, self.dev)
        longest = max(sum(eps[i].T + 1 for i in g) for g in D.worlds(eps))
        self.st = m.denoiser.place.store(n, longest + P + 64, self.dev, blank=P)
        self.seed = seed
        self.turn = 0
        self.noise = torch.Generator(self.dev).manual_seed(seed * 1_000_003 + 17)
        self.draw = torch.Generator(self.dev).manual_seed(seed * 1_000_003 + 71)

    @torch.no_grad()
    def begin(self):
        c = self.tape.next(64)
        m, p, st = self.m, self.P, self.st
        st.room(64, p)
        boot = TR.bootstrap_rows(self.cfg, self.seed, self.turn)
        self.turn += 1
        with autocast():
            now = {
                k: torch.as_tensor(c[k][:, p - 1 : p + 1], device=self.dev) for k in ("reward", "terminated", "first", "valid")
            }
            m.denoiser.place.settle(
                st, now, 1, m.outcome.surprise(self.cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1])
            )
        return c, boot

    @torch.no_grad()
    def observe(self, c, boot, lo, hi):
        p = self.P
        m = self.m
        rows = slice(lo, hi)
        st = self.st.lanes(rows)
        a = []
        with autocast():
            _, carry, cache, record = TR.p1_losses(
                m,
                D.select(c, rows),
                M.carry_rows(self.carry, rows),
                self.cache[rows],
                self.cfg,
                boot[rows],
                0,
                self.record[rows],
                st,
                aside=a,
            )
            M.carry_put(self.carry, rows, carry)
            self.cache[rows] = cache
            self.record[rows] = record
            seen = MO.look_on(m, self.cfg, a[0], st, self.noise)
            seen.teach = a[0]["c"]["teach"][:, p:]
        return seen

    def step(self):
        c, boot = self.begin()
        seen = self.observe(c, boot, 0, len(c["teach"]))
        self.st.t += 64
        return seen, c


class Offers:
    """Only the 96-dimensional whole-moment output is actor-specific. It must retain its gradient.
    Everything else is recomputed once per stream under the frozen shared field code."""

    @torch.no_grad()
    def __init__(self, first, f, st, seen, generator):
        self.k, self.v, self.bulk = first.remember(f, st, seen, draw=generator)
        assert self.v.shape[-1] == 256 and first.whole.out_features == 96 and seen.row.shape[0] == 1
        lane, rows, cell, ok = first.drawn
        assert (lane == 0).all()
        stop = max(int(seen.row.max()), 1)
        assert (rows < stop).all()
        codes, there = st.split(f, slice(0, stop))
        self.raw = f.whole(codes, there).flatten(0, 1)
        self.indices = rows

    def for_motor(self, mo):
        values = self.v.clone()
        dynamic = mo.whole(self.raw)
        values[:, 1:, 80:176] = MO.Take.apply(dynamic, self.indices)
        return self.k, values, self.bulk


def build(cfg, f, kinds, seed, device="cuda"):
    learners = {}
    for tag in kinds:
        with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
            torch.manual_seed(seed)
            net = Motor(cfg, sum(f.moments.values()), tag).to(device)
        learners[tag] = net
    ref = next(iter(learners.values()))
    for net in learners.values():
        assert all(torch.equal(x, y) for x, y in zip(net.parameters(), ref.parameters(), strict=True))
    return learners


def metrics(logits, y, none):
    valid = y < none
    loss = F.cross_entropy(logits.view(-1, none), y.flatten().clamp(max=none - 1), reduction="none").view_as(y)
    return (loss * valid).sum(), ((logits.argmax(-1) == y) & valid).sum(), valid.sum()


class Training:
    def __init__(self, m, cfg, episode, kinds, seed, n, steps):
        self.cfg = cfg
        self.f = f = m.denoiser.place.fields
        self.kinds = kinds
        self.n = n
        self.updates = steps
        self.stream = Stream(m, cfg, episode, n, seed)
        self.nets = build(cfg, f, kinds, 1225 + seed)
        self.states = {k: [None] * n for k in self.nets}
        o = cfg["motor"]
        self.opt = {
            k: torch.optim.AdamW(v.parameters(), lr=o["lr"], betas=o["betas"], weight_decay=o["weight_decay"])
            for k, v in self.nets.items()
        }
        self.none = cfg["data"]["actions"]
        self.log = []
        self.history = hashlib.sha256()
        self.seen = 0

    def step(self, turn, clock=False, verify=False):
        wall = time.monotonic()

        def sync():
            if clock:
                torch.cuda.synchronize()

        tick = {}

        def record(who):
            sync()
            old = time.monotonic()
            tick[who] = tick.get(who, 0) + old - self.last
            self.last = old

        self.last = wall
        ratio = turn / self.updates
        scale = min(1.0, turn / max(1, 0.05 * self.updates)) * (0.55 + 0.45 * math.cos(math.pi * max(0.0, ratio - 0.05) / 0.95))
        rate = self.cfg["motor"]["lr"] * scale
        for opt in self.opt.values():
            opt.zero_grad(set_to_none=True)
            for q in opt.param_groups:
                q["lr"] = rate
        data, boot = self.stream.begin()
        total = int((data["teach"][:, self.stream.P :] < self.none).sum())
        self.seen += total
        for field in ("ts", "episode", "fixation", "teach", "reward", "action", "world"):
            self.history.update(data[field].tobytes())
        st = self.stream.st
        score = defaultdict_zero(self.nets)
        for lo in range(0, self.n, 4):
            hi = min(lo + 4, self.n)
            x = self.stream.observe(data, boot, lo, hi)
            record("observation")
            for i in range(lo, hi):
                s = slice(i, i + 1)
                seen = x.streams(slice(i - lo, i - lo + 1))
                store = st.lanes(s)
                with autocast():
                    offers = Offers(next(iter(self.nets.values())), self.f, store, seen, self.stream.draw)
                record("offers")
                for name in self.kinds:
                    net = self.nets[name]
                    with autocast():
                        mem = offers.for_motor(net)
                        r = net.decide(self.f, seen, mem, self.states[name][i])
                        if verify and name == self.kinds[0]:
                            assert torch.equal(mem[1], offers.v)
                        loss, right, got = metrics(r.logits, seen.teach, self.none)
                        self.states[name][i] = r.memory
                    (loss / max(1, total)).backward()
                    score[name].append(torch.stack([loss.detach(), right, got]))
                    del loss, r, mem
                    record(name)
                del seen, offers
            del x
        st.t += 64
        stats = {}
        for k, model in self.nets.items():
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            self.opt[k].step()
            l, c, d = torch.stack(score[k]).sum(0).tolist()
            assert d == total
            stats[k] = [l / max(1, d), c / max(1, d), float(gn)]
        record("optimizer")
        stat = dict(
            update=turn,
            rate=rate,
            total=total,
            seen=self.seen,
            summary=stats,
            history=st.t,
            clock=tick if clock else None,
            wall=time.monotonic() - wall,
            peak=torch.cuda.max_memory_allocated() / 2**30,
        )
        self.log.append(stat)
        return stat

    def save(self, d):
        for name, net in self.nets.items():
            torch.save(
                dict(kind=name, model=net.state_dict(), history=self.history.hexdigest(), labels=self.seen, steps=len(self.log)),
                d / (name + ".pt"),
            )
        (d / "history.json").write_text(json.dumps(self.log, indent=1, allow_nan=False) + "\n")


def defaultdict_zero(keys):
    return {k: [] for k in keys}


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", choices=CONFIG, default=list(CONFIG))
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--variants", default="base")
    p.add_argument("--preview", type=int, default=0)
    p.add_argument("--half", action="store_true")
    a = p.parse_args()
    from variants import install

    TR.pin_kernels()
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(0.84)
    m, cfg, ck = frozen("cuda")
    split = D.load_split(cfg)
    eps = split["train"]
    if a.profile and a.preview:
        eps = [e for c in cfg["data"]["corpora"] for e in [x for x in eps if x.store == c["store"]][: a.preview]]
    study = Training(m, cfg, eps, a.arms, a.seed, a.streams, a.steps)
    del ck
    name = f"{WORLD}_{a.seed}"
    path = HERE / "run" / name
    if not a.profile:
        path.mkdir(exist_ok=False)
    with install(a.variants):
        for number in range(1, a.steps + 1):
            row = study.step(number, a.profile, verify=number in (1, 4))
            if a.profile or number == 1 or number % 25 == 0 or number == a.steps:
                print(json.dumps(row, allow_nan=False), flush=True)
            if not a.profile and a.half and number == a.steps // 2:
                sub = path / "half"
                sub.mkdir()
                study.save(sub)
    if a.profile:
        (HERE / (f"price_{WORLD}_{a.streams}_" + a.variants + ".json")).write_text(json.dumps(study.log, allow_nan=False))
    else:
        study.save(path)
    print("done", name, len(study.log), study.history.hexdigest(), study.seen)


if __name__ == "__main__":
    main()

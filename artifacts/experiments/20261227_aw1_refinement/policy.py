"""A matched, actor-only loss on four causal organizations of one decision."""

import contextlib, math, time
from context import MO, TR, torch, ACTORS, fingerprint, to_device
import course as C


@contextlib.contextmanager
def read_only(fields):
    # A fresh actor uses the common AP1 views as inputs. No teacher trains
    # those views, and recomputing the observed frame cannot change the EMA.
    ps = list(fields.parameters())
    enabled = [p.requires_grad for p in ps]
    watching = fields.watching
    pending = len(getattr(fields, "_pending", []))
    try:
        fields.watching = False
        for p in ps:
            p.requires_grad_(False)
        yield
    finally:
        for p, active in zip(ps, enabled):
            p.requires_grad_(active)
        fields.watching = watching
        assert pending == len(getattr(fields, "_pending", []))


def remember_graph(states):
    # Never serialize an entire training chunk's activations through a
    # sliced view of the last few keys. Preserve the actual temporal states.
    return MO.each(states, lambda x: x.detach().clone())


def gradient_version(model):
    return {n: (id(p.grad), p.grad._version) if p.grad is not None else None for n, p in model.named_parameters()}


class Learners:
    def __init__(self, net, cfg, budget, seed=1226, kinds=ACTORS, watch=None, device="cuda"):
        f = net.denoiser.place.fields
        self.model, self.cfg = net, cfg
        self.f, self.device = f, torch.device(device)
        self.seed, self.budget = seed, budget
        self.nets = C.build(cfg, f, kinds, seed, device)
        self.none = cfg["data"]["actions"]
        self.width = cfg["motor"]["entries"]
        # Change only initialization in the independent policy replicate.
        # The sensory and memory draw streams have fixed seeds.
        self.context_noise = torch.Generator(device).manual_seed(1226 * 1_000_003 + 17)
        self.samples = torch.Generator(device).manual_seed(1226 * 1_000_003 + 71)
        self.watch = tuple(watch or [0, 1, 2, 3, 8, 9, 10, 11])
        self.hist = {k: {i: None for i in self.watch} for k in self.nets}
        self.labels = 0
        self.recipe = s = cfg["motor"]
        self.options = {
            k: torch.optim.AdamW(
                v.parameters(), lr=s["lr"], betas=tuple(s["betas"]), weight_decay=s["weight_decay"]
            )
            for k, v in self.nets.items()
        }
        for mo in self.nets.values():
            # The analytic CPU reference uses full precision outside the
            # memory-attention kernel. The GPU trains under bf16 autocast.
            if device == "cpu":
                for a in mo.asks.values():
                    a.back.register_forward_pre_hook(lambda module, x: (x[0].float(),))
        assert len({sum(p.numel() for p in mo.parameters()) for mo in self.nets.values()}) == 1

    def state(self):
        return dict(
            seed=self.seed,
            budget=self.budget,
            watch=self.watch,
            labels=self.labels,
            agents={k: v.state_dict() for k, v in self.nets.items()},
            opt={k: v.state_dict() for k, v in self.options.items()},
            history=self.hist,
            noise=self.context_noise.get_state(),
            draw=self.samples.get_state(),
        )

    def load(self, state):
        assert (self.seed, self.budget, self.watch) == (state["seed"], state["budget"], state["watch"])
        self.labels = state["labels"]
        assert tuple(state["agents"]) == tuple(self.nets)
        for k, v in self.nets.items():
            v.load_state_dict(state["agents"][k])
            self.options[k].load_state_dict(state["opt"][k])
        self.hist = to_device(state["history"], self.device)
        self.context_noise.set_state(state["noise"].cpu())
        self.samples.set_state(state["draw"].cpu())

    def begin(self, turn, y):
        self.y = y
        self.num = int((y[list(self.watch)] < self.none).sum())
        self.seen = []
        self.measures = {k: [] for k in self.nets}
        self.cost = 0.0
        step = turn / self.budget
        rate = (
            self.recipe["lr"]
            * min(1.0, turn / max(1, self.budget * 0.05))
            * (0.55 + 0.45 * math.cos(math.pi * max(0.0, step - 0.05) / 0.95))
        )
        self.rate = rate
        for op in self.options.values():
            op.zero_grad(set_to_none=True)
            for g in op.param_groups:
                g["lr"] = rate

    def lane(self, seen, store, i, verify=False):
        # These are the very same offers at this instant. The selection
        # module does not see the target or even whether the step is scored.
        # The first network supplies temporary values under no_grad. End
        # that autocast scope before any trainable projection is evaluated.
        with TR.autocast(self.device, self.cfg):
            offers = C.Offers(next(iter(self.nets.values())), self.f, store, seen, self.samples)
        self.seen.append(i)
        for name, mo in self.nets.items():
            with TR.autocast(self.device, self.cfg):
                values = offers.for_motor(mo)
                assert values[1].requires_grad and not values[0].requires_grad
                if verify and name == next(iter(self.nets)):
                    assert torch.equal(values[1], offers.v)
                r = mo.decide(self.f, seen, values, self.hist[name][i])
                self.hist[name][i] = remember_graph(r.memory)
                # Access to demonstrations starts after the command is computed.
                y = torch.as_tensor(self.y[i : i + 1], device=r.logits.device)
                loss, right, count = C.metrics(r.logits, y, self.none)
                self.measures[name].append(torch.stack([loss.detach(), right, count]))
            (loss / max(1, self.num)).backward()
            if verify:
                assert mo.whole.weight.grad is not None
            del loss, r, values

    def observe(self, aside, store, rows, verify=False):
        """One world microbatch and its watched streams, contiguous by construction."""
        chosen = [int(r) for r in rows if r in self.watch]
        if not chosen:
            return
        assert chosen == list(range(chosen[0], chosen[-1] + 1))
        sl = slice(chosen[0] - int(rows[0]), chosen[-1] - int(rows[0]) + 1)
        stamp = time.monotonic()
        if verify:
            grads = gradient_version(self.model)
            state = fingerprint(self.f.state_dict())
            rng = torch.get_rng_state()
            gpur = torch.cuda.get_rng_state() if self.device.type == "cuda" else None
        with read_only(self.f):
            part = MO.each(aside, lambda x: x[sl].detach())
            bank = store.lanes(sl)
            with TR.autocast(self.device, self.cfg):
                features = MO.look_on(self.model, self.cfg, part, bank, self.context_noise)
            assert not features.after.requires_grad and not features.before.requires_grad
            if verify:
                for n in self.f.NEXT:
                    assert not features.there[n].any()
                assert not any(z.requires_grad for k, v, _ in features.layers for z in (k, v))
            for j, i in enumerate(chosen):
                one = slice(j, j + 1)
                self.lane(features.streams(one), bank.lanes(one), i, verify)
        if verify:
            assert grads == gradient_version(self.model)
            assert state == fingerprint(self.f.state_dict())
            assert torch.equal(rng, torch.get_rng_state())
            if gpur is not None:
                assert torch.equal(gpur, torch.cuda.get_rng_state())
        self.cost += time.monotonic() - stamp

    def finish(self):
        assert sorted(self.seen) == sorted(self.watch)
        self.labels += self.num
        stats = {}
        traces = {}
        for k, mo in self.nets.items():
            if len(self.seen):
                traces[k] = torch.stack(
                    [p.grad.float().norm() for p in (mo.out.weight, mo.correct.weight, mo.whole.weight)]
                ).tolist()
            gn = torch.nn.utils.clip_grad_norm_(mo.parameters(), self.recipe["grad_clip"], error_if_nonfinite=True)
            self.options[k].step()
            loss, correct, count = torch.stack(self.measures[k]).sum(0).tolist()
            assert count == self.num
            stats[k] = [loss / max(1, count), correct / max(1, count), float(gn)]
        return dict(
            n=self.num,
            labels=self.labels,
            scores=stats,
            readout_grad=traces,
            rate=self.rate,
            actor_elapsed=self.cost,
        )

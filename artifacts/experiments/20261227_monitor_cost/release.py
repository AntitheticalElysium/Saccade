"""Specialize only an evaluator whose past is empty in *every* arm.

Cache the fixed sensory encoding per batch, never a sampled eye, Mamba
carry, feature computed with a belief, or credit. Treat a changed fixation
as a failure even if the same head happens to pass.
"""

from common import M, D, BASE, torch, np, load, install, MODE, save, patch
from saccade import predictive_eye as PE, gaze_rollout as GR
import sys, inspect, contextlib, tempfile, hashlib, time, json, gc


def blank(self, p, key, what, born, now, gone):
    # The residual the reader learned when all scores are null can be nonzero.
    q = self.question
    empty = p.new_zeros(*p.shape[:-1], self.read[0].in_features - p.shape[-1])
    return self.read(torch.cat([q.norm(p), empty], -1))


def verify_empty(model, dev):
    g = torch.Generator(dev).manual_seed(9911)
    m = model.belief.recollection
    rows = []
    for b, t, r in [(1, 1, 8), (2, 7, 257), (16, 1, 2815), (16, 32, 1 if dev == "cpu" else 2815)]:
        x = torch.randn(b, t, model.cfg["belief"]["width"], device=dev, generator=g)
        p = m.nothing(b, device=dev, rows=r)
        # Values and keys never matter if all born indices are invalid.
        p.key.normal_(generator=g)
        p.what.normal_(generator=g)
        gone = torch.zeros(b, t, dtype=torch.bool, device=dev)
        args = (x, p.key, p.what, p.born, p.now, gone)
        a = m.ask(*args)
        z = blank(m, *args)
        torch.testing.assert_close(a, z, atol=0, rtol=0)
        rows.append([b, t, r, float(z.norm())])
    return rows


class Common:
    """Cache lives for only one set of reciprocal tapes."""

    def __init__(self, roll):
        self.roll = roll
        ns = inspect.unwrap(roll.__class__.__call__).__globals__
        self.eligible = ns["eligible"]
        self.lite = ns["lite"]
        self.data = None
        self.inputs = None
        self.saved = 0

    def fixed(self, data, pre, record, context, seed):
        r = self.roll
        key = (int(seed), pre, context)
        if self.data is data:
            assert self.identity == key
            self.saved += 1
            return self.inputs
        self.data = data
        self.identity = key
        self.inputs = None
        den = r.model.denoiser
        dev = r.device
        assert pre == 32 and pre == r.tile
        with torch.autocast("cuda", torch.bfloat16, enabled=r.autocast):
            p, v = r.model.perception.periphery(data["frames"])
        tau = context / den.k_max
        code = torch.full_like(data["prev_action"], M.shortcut_code(context, den.k_max.bit_length() - 1, den.k_max))
        g = torch.Generator(dev).manual_seed(seed)
        pc = p * tau + (1 - tau) * torch.randn(p.shape, device=dev, generator=g)
        vc = v * tau + (1 - tau) * torch.randn(v.shape, device=dev, generator=g)
        fresh = data["first"].clone()
        fresh[:, 1:] &= data["world"][:, 1:] != data["world"][:, :-1]
        # Trace.after is empty. Noise for that unused tensor consumes no
        # shared RNG, as the generator above is local and ends here.
        out = []
        for left in range(0, p.shape[1], r.tile):
            right = min(left + r.tile, p.shape[1])
            s = slice(left, right)
            with torch.autocast("cuda", torch.bfloat16, enabled=r.autocast):
                rin, rst = r.model.record.scan(p[:, s], data["first"][:, s], record)
                record = rst[:, -1].clone()
                if right <= pre:
                    continue
                base = GR.physical_base(den, pc[:, s], vc[:, s], rin, code[:, s], data["prev_action"][:, s])
                base = tuple(z.transpose(0, 1).contiguous().unsqueeze(2) for z in base)
            for t in range(max(pre, left), right):
                sl = lambda x: x[:, t : t + 1].contiguous()
                args = (
                    data["frames"][:, t].contiguous(),
                    sl(p),
                    sl(v),
                    rst[:, t - left : t - left + 1].contiguous(),
                    data["first"][:, t].contiguous(),
                    fresh[:, t].contiguous(),
                    data["valid"][:, t].contiguous(),
                    *(sl(data[k]) for k in ("reward", "terminated", "action")),
                    data["position"][:, t].contiguous(),
                )
                out.append((args, tuple(z[t - left] for z in base)))
        self.inputs = out
        return out

    def __getattr__(self, k):
        return getattr(self.roll, k)

    def __call__(self, data, pre, carry, belief, record, u, context, seed, audit):
        assert type(audit) is PE.Trace
        r = self.roll
        fixed = self.fixed(data, pre, record, context, seed)
        small, sites = self.eligible(r, audit)
        assert not sites
        pred = belief[:, pre]
        choices = []
        for t, (terms, base) in enumerate(fixed):
            audit.before(t + pre, carry, pred)
            args = (*terms[:4], pred, *terms[4:-1], u[:, t].contiguous(), terms[-1])
            if small is None:
                look, pr, pred, carry, _ = r.step(args, carry, base)
            else:
                look, pr, pred, carry, _ = self.lite(small, args, carry, ())
            choices.append(look.clone())
        return torch.stack(choices, 1), None


class Record:
    def __init__(self, roll):
        self.roll = roll
        self.receipt = []

    def __getattr__(self, k):
        return getattr(self.roll, k)

    def __call__(self, *a, **kw):
        x, p = self.roll(*a, **kw)
        self.receipt.append(x.clone())
        return x, p


def verify_logits(mode, record, eyes):
    # Same thresholds as Controller.release, no modification or re-release.
    result = record["readings"]
    for choice, eff in result.items():
        if choice == "census":
            continue
        if eff is None:
            continue
        for group, row in eff.items():
            if row is None:
                continue
            assert np.isfinite([row[k] for k in ("mean", "lower", "upper")]).all()
    return result


def values(data):
    if isinstance(data, dict):
        for key in sorted(data):
            yield from values(data[key])
    elif data is not None and isinstance(data, (int, float)):
        yield float(data)


@torch.no_grad()
def perform(m, cfg, state, older, eps, mode):
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as scope:
        c = PE.Controller(m, cfg, folder, torch.device("cuda"), 1)
        c.load_state(
            dict(
                state,
                trace_rows=0,
                log_bytes=0,
                published=older["published"],
                served_version=older["served_version"],
            )
        )
        standard = c.rollout
        before = torch.cuda.get_rng_state()
        room = m.belief.recollection.room
        try:
            if mode != "base":

                def fail(*a, **kw):
                    raise ValueError("refuse nonempty memory in a blank specialization")

                m.belief.recollection.room = 1
                scope.enter_context(patch.object(M.Recollection, "past", fail))
                scope.enter_context(patch.object(M.Recollection, "ask", blank))
            c.rollout = Record(Common(standard) if mode == "reuse" else standard)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            result = PE.qualify(m, c, eps)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            seen = torch.stack(c.rollout.receipt).cpu().numpy()
            stamp = hashlib.sha256(seen.tobytes()).hexdigest()
            assert torch.equal(before, torch.cuda.get_rng_state())
            record = dict(
                mode=mode,
                seconds=elapsed,
                peak=torch.cuda.max_memory_allocated() / 2**30,
                readings=result,
                all_looks=int(seen.size),
                choices=stamp,
                reused=c.rollout.saved if mode == "reuse" else 0,
            )
            return record, seen
        finally:
            m.belief.recollection.room = room


@torch.no_grad()
def test(dev, k, limited=0):
    net, cfg, ck = load(k, dev)
    proof = verify_empty(net, dev)
    print("empty response checks", proof, flush=True)
    if dev == "cpu":
        with install(MODE), tempfile.TemporaryDirectory() as folder:
            eye = PE.Controller(net, cfg, folder, torch.device(dev), 1)
            internal = Common(eye.rollout)
            assert callable(internal.eligible) and callable(internal.lite)
        save("null_cpu", proof)
        return
    prev = torch.load(BASE / f"ckpt_{k - 1:02d}.pt", map_location="cpu", mmap=True, weights_only=False)[
        "fixation_controller"
    ]
    tr = D.load_split(cfg)
    eps = [e for e in tr["monitor"] if not e.world]
    if limited:
        eps = eps[:limited]
    maxworld = max(sum(tr["train"][i].T + 1 for i in group) for group in D.worlds(tr["train"]))
    net.belief.recollection.room = maxworld + cfg["data"]["context_prefix"] + max(cfg["data"]["chunk_steps"])
    recorded = next(
        json.loads(s)
        for s in (BASE / "predictive_gaze.jsonl").read_text().splitlines()
        if '"release_frames": 25600000' in s
    )
    out = []
    with install(MODE):
        for option in ("base", "small", "reuse"):
            gc.collect()
            torch.cuda.empty_cache()
            row, tape = perform(net, cfg, ck["fixation_controller"], prev, eps, option)
            if option == "base":
                reference = tape
                raw = np.array(list(values(row["readings"])))
                if not limited:
                    row["vs_saved"] = np.max(np.abs(raw - np.array(list(values(recorded["readings"])))))
                    assert row["vs_saved"] < 1.0e-6, row["vs_saved"]
            row["look_changes"] = int(np.count_nonzero(reference != tape))
            row["reading_delta_max"] = np.max(np.abs(raw - np.array(list(values(row["readings"])))))
            print(option, row["seconds"], row["look_changes"], row["reading_delta_max"], flush=True)
            out.append(row)
            save(f"release_{limited}", out)
    assert all(r["look_changes"] == 0 and r["reading_delta_max"] < 1.0e-7 for r in out)


if __name__ == "__main__":
    test(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)

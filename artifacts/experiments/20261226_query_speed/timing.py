"""Isolated timing of the actual pilot update, starting at an immutable checkpoint.
No imports of, writes to, or timing of another process. A few hooks on the
unchanged trainer delimit the region, handle a private trace and skip old reports.
"""

import subprocess, os
import inspect, time, tempfile, json, math, hashlib, argparse, gc, collections, contextlib, functools
from pathlib import Path
import numpy as np
from base import DIR, BASE, WORLD, TR, M, MO, AS, torch
import variants


def summed(x):
    s = collections.defaultdict(float)
    for w in x:
        for k, v in w.items():
            s[k] += float(v) / len(x)
    return dict(sorted(s.items(), key=lambda kv: -kv[1]))


def monitor(func, name):
    @functools.wraps(func)
    def clock(*a, **kw):
        if not Clock.record or torch.cuda.is_current_stream_capturing():
            return func(*a, **kw)
        pair = Clock.start(name)
        try:
            return func(*a, **kw)
        finally:
            Clock.end(pair)

    return clock


def fingerprint(x):
    a = x.detach().cpu().contiguous().numpy()
    return hashlib.blake2b(a.tobytes(), digest_size=10).hexdigest()


class Clock:
    record = False

    @staticmethod
    def start(name):
        prefix = Clock.stack[-1][0] + "/" if Clock.stack else ""
        t = torch.cuda.Event(enable_timing=True)
        t.record()
        item = [prefix + name, t, None]
        Clock.events.append(item)
        Clock.stack.append(item)
        return item

    @staticmethod
    def end(item):
        assert item is Clock.stack.pop()
        item[2] = torch.cuda.Event(enable_timing=True)
        item[2].record()

    @staticmethod
    def segment(name):
        if not Clock.record:
            return
        if Clock.stack:
            Clock.end(Clock.stack[-1])
        assert not Clock.stack
        if name:
            Clock.start(name)


@contextlib.contextmanager
def hooks(profile):
    if not profile:
        yield
        return
    marks = [
        (MO, "look_on", "view"),
        (MO.Watcher, "lose", "loss"),
        (MO.Motor, "remember", "gather"),
        (MO.Motor, "think", "think"),
        (MO.Ask, "forward", "query"),
        (MO.Take, "backward", "scatter"),
        (M.PlaceStore, "candidates", "candidates"),
        (M.PlaceStore, "rekey", "rekey"),
        (M.PlaceMemory, "read", "lookup"),
        (M.PlaceMemory, "ask", "weights"),
        (M.PlaceMemory, "hear", "values"),
        (M.Recollection, "past", "past"),
        (M.Recollection, "ask", "aggregate"),
        (M.Belief, "forward", "belief"),
        (M.Block, "dense_time", "temporal"),
        (M.Block, "forward", "block"),
        (AS.Recall, "forward", "recall"),
        (AS.Recall, "backward", "transpose"),
        (M.Denoiser, "forward", "den"),
        (AS.Fields, "thing", "cell_codes"),
        (M.Perception, "forward", "sense"),
        (M.Record, "scan", "scan"),
        (M.PlaceMemory, "run", "write"),
        (AS.Question, "forward", "form"),
    ]
    old = []
    try:
        for obj, name, tag in marks:
            fun = inspect.getattr_static(obj, name)
            old.append((obj, name, fun))
            wrapped = monitor(getattr(obj, name), tag)
            setattr(obj, name, staticmethod(wrapped) if isinstance(fun, staticmethod) else wrapped)
        yield
    finally:
        for obj, name, fun in reversed(old):
            setattr(obj, name, fun)


def digest(file):
    with open(file, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def weights(model, watcher, grad):
    for pre, m in [("world", model), ("motor", watcher.motor)]:
        for n, p in m.named_parameters():
            z = p.grad if grad else p
            if z is None:
                continue
            yield pre + "." + n, z.detach()


def thermal():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.free", "--format=csv,noheader"],
        text=True,
    ).strip()


class Trial:
    def __init__(self, args, tag, reference):
        self.args, self.mode, self.reference = args, tag, reference
        self.path = BASE / f"ckpt_{args.ck:02d}.pt"
        assert self.path.is_file() and args.ck in (1, 2)
        self.info = dict(
            view=tag,
            device_before=thermal(),
            experiment_hashes={f.name: digest(f) for f in [*sorted(DIR.glob("*.py")), *sorted(DIR.glob("*.cu"))]},
            settings={k: v for k, v in os.environ.items() if k.startswith("QS_")},
            world=WORLD,
            seed=1,
            checkpoint=self.path.name,
            ckhash=digest(self.path),
            start_epoch=time.time(),
            options=vars(args),
            runtime=torch.__version__,
            device=torch.cuda.get_device_name(),
            peak_start_free_gib=torch.cuda.mem_get_info()[0] / 2**30,
        )
        self.rows = []
        self.details = []
        self.samples = collections.defaultdict(list)
        self.keys = []

    def chosen(self):
        return len(self.rows) in (0, self.args.n - 1) and self.args.compare

    def trace(self, ctrl, data):
        # No old trace is read during update. Shape guards expect corresponding byte offsets.
        for path, size in [
            (ctrl.trace, data["trace_rows"] * TR.Controller.load_state.__globals__["TRACE"].itemsize),
            (ctrl.log, data["log_bytes"]),
        ]:
            assert path.parent.resolve().is_relative_to((DIR / "run").resolve())
            with open(path, "wb") as f:
                f.truncate(size)
        ctrl.load_state(data)
        self.info["original_served"] = ctrl.served_version
        if self.args.eye_cost == "candidate":
            assert self.args.quality == 0 and ctrl.initialized and ctrl.version > 0
            ctrl.published.load_state_dict(ctrl.candidate.state_dict())
            ctrl.served_version = ctrl.version
            ctrl.mixture.fill_(ctrl.settings["learned_share"])
        elif self.args.eye_cost == "shadow":
            assert not self.args.quality
            ctrl.served_version = 0
            ctrl.mixture.zero_()
        self.info.update(served=ctrl.served_version, eye_mixture=float(ctrl.mixture))

    def attach(self, motor):
        if not self.args.compare:
            return

        def tap(name, pick):
            def save(m, x, v):
                if self.chosen() and self.inloop:
                    self.samples[name].append(pick(v).detach().float().cpu().contiguous())

            return save

        motor.motor.register_forward_hook(tap("commands", lambda z: z[0]))

        # One fixed subset of channels per frame from the actual scored student.
        def world(m, args, out):
            if self.chosen() and torch.is_grad_enabled() and self.inloop:
                for key, x in zip(("coarse", "fine", "light"), out):
                    self.samples[key].append(x.detach().float().cpu().contiguous())

        motor.model.denoiser.register_forward_hook(world)

    def begin(self, S, u):
        self.inloop = True
        Clock.events = []
        Clock.stack = []
        self.samples.clear()
        self.update = u
        self.steps = S
        self.wall = time.perf_counter()
        Clock.record = self.args.profile
        Clock.segment("data")

    def compare(self, name, z):
        value = z.detach().float().cpu()
        if self.reference is None:
            return
        if name not in self.reference:
            self.reference[name] = value.clone()
            return
        ref = self.reference[name]
        assert value.shape == ref.shape
        y = (value - ref).double()
        part = name.split("/")[1]
        d = self.diff.setdefault(part, dict(num=0, changed=0, max=0.0, ss=0.0, base=0.0, dot=0.0, ss2=0.0, arg=0, total=0))
        d["num"] += ref.numel()
        d["changed"] += int(torch.count_nonzero(y))
        if y.numel():
            d["max"] = max(d["max"], float(y.abs().max()))
        d["base"] += ref.double().square().sum().item()
        d["ss"] += y.square().sum().item()
        d["ss2"] += value.double().square().sum().item()
        d["dot"] += (value.double() * ref.double()).sum().item()
        if part in ("commands", "eye"):
            d["total"] += ref.numel() // ref.shape[-1]
            d["arg"] += int((value.argmax(-1) != ref.argmax(-1)).sum())

    def collect(self, model, watcher, cache, record, place, st, chunk, carry):
        self.diff = {}
        if self.chosen():
            u = str(self.update)
            for kind, arr in self.samples.items():
                self.compare(u + "/" + kind, torch.cat(arr, 0))
            for grad in [False, True]:
                for n, t in weights(model, watcher, grad):
                    architecture = ".".join(n.split(".")[:2])
                    if "denoiser.place" in n:
                        architecture = "world.place"
                    tag = "grads_" if grad else "params_"
                    self.compare(u + "/" + tag + architecture + "/" + n, t)
            self.compare(u + "/cache", cache)
            self.compare(u + "/record", record[:, ::10])
            for field in ("look", "sharp", "codes", "quality", "value"):
                z = getattr(place, field)
                sl = slice(place.t - self.steps, place.t)
                self.compare(u + "/stored/" + field, z[:, :, sl] if field == "value" else z[:, sl])
            for d in self.diff.values():
                d["rel"] = math.sqrt(d["ss"] / max(d["base"], 1e-50))
                d["cosine"] = d["dot"] / max(math.sqrt(d["ss2"] * d["base"]), 1e-50)
            if self.reference is not None and self.mode not in ("base", "world") and not self.diff:
                raise RuntimeError("empty comparison")

    def finish(self, st, model, watcher, cache, record, place, logs, gn, chunk, carry, controller):
        Clock.segment(None)
        Clock.record = False
        self.inloop = False
        torch.cuda.synchronize()
        dt = time.perf_counter() - self.wall
        end = time.time()
        totals = collections.defaultdict(float)
        for name, a, b in Clock.events:
            totals[name] += a.elapsed_time(b) / 1e3
        self.details.append(dict(totals))
        self.collect(model, watcher, cache, record, place, st, chunk, carry)
        row = dict(
            u=self.update + 1,
            seconds=dt,
            epoch=end,
            steps=self.steps,
            history=place.t,
            peak=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            norm=gn,
            motor_norm=float(watcher.norm),
            fix=int(chunk["first"].sum()),
            labels=controller.labelled,
            **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},
        )
        for name, b in [("gaze", chunk["fixation"]), ("action", chunk["action"]), ("reward_seq", chunk["reward"])]:
            row[name] = hashlib.blake2b(np.asarray(b).tobytes(), digest_size=10).hexdigest()
        if "world" in variants.flags(self.mode):
            assert not watcher.log and not list(watcher.motor.parameters()) and "teach" not in chunk
            row.update(lessons=0)
        if len(watcher.log):
            l, r, n, _ = zip(*watcher.log[-8:])
            row.update(cmd_nll=sum(l) / max(sum(n), 1), cmd_accuracy=sum(r) / max(sum(n), 1), lessons=sum(n))
        row.update(rng=fingerprint(torch.cuda.get_rng_state()), draw=fingerprint(watcher.dice.get_state()), compare=self.diff)
        if not all(math.isfinite(x) for x in row.values() if isinstance(x, float)):
            raise ValueError("nonfinite result")
        self.rows.append(row)
        if len(self.rows) == self.args.n and self.args.quality:
            self.snapshot = (
                self.mode,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in watcher.motor.state_dict().items()},
            )
        print("step", self.mode, row["u"], round(dt, 4), round(row["peak"], 2), round(row["g1"], 6), round(gn, 4), flush=True)

    def trainer(self):
        source = inspect.getsource(TR.p1)

        def change(a, b):
            nonlocal source
            assert source.count(a) == 1, (a, source.count(a))
            source = source.replace(a, b)

        change('latest = out_dir / "latest.pt"', "latest = trial.path")
        change('controller.load_state(ck["fixation_controller"])', 'trial.trace(controller,ck["fixation_controller"])')
        change("        del ck", "        trial.attach(watcher)\n        del ck") if source.count(
            "        del ck"
        ) == 1 else change("        del ck\n", "        trial.attach(watcher)\n        del ck\n")
        change("if k not in done", "if checkpoints and k not in done")
        change("        chunk = streams.next(S)", '        trial.begin(S,st["update"])\n        chunk = streams.next(S)')
        for anchor, title in [
            ('        fields.join(st["frames"])', "eye_acquire"),
            ("        watcher.begin(f)", "setup"),
            ("            terms, carry_new", "world_f"),
            ("            watcher.world(loss)", "world_b"),
            ("            watcher.learn(aside", "motor"),
            ("            M.carry_put(carry", "transfer"),
            ("        gn = float", "apply"),
            ("        controller.learn(observed)", "eye_teach"),
            ("        opt.step()", "world_opt"),
        ]:
            change(anchor, anchor[: len(anchor) - len(anchor.lstrip())] + 'Clock.segment("' + title + '")\n' + anchor)
        change(
            '        st["update"] += 1',
            '        st["update"] += 1\n        trial.finish(st,model,watcher,cache,record,place,logs,gn,chunk,carry,controller)',
        )
        # Keep the original log resets every interval, including Watcher.news(). No checkpoint path may write.
        change("        atomic_checkpoint(snapshot(), latest)", '        raise AssertionError("no checkpoint creation")')
        change("            atomic_checkpoint(ck, latest)", '            raise AssertionError("no checkpoint creation")')
        change("    out_dir.mkdir", "    assert not checkpoints\n    out_dir.mkdir")
        if "lazy" in variants.flags(self.mode):
            change(
                "past = model.belief.recollection.past(place, model.belief.recollection.room)",
                'past = lazy(controller,chunk,st["frames"],model,place)',
            )
        d = {**vars(TR), "lazy": variants.lazy, "trial": self, "Clock": Clock}
        if "world" in variants.flags(self.mode):
            import world_only

            source = world_only.source(source)
            d["Plain"] = world_only
        exec(compile(source, "<private trial>", "exec"), d)
        return d["p1"]

    def run(self):
        g = self.args
        cfg = TR.load_cfg()
        self.inloop = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        no_expert=contextlib.nullcontext()
        if "world" in variants.flags(self.mode):
            import world_only
            no_expert=world_only.without_teacher()
            self.info["expert_access_disabled"]=True
        with tempfile.TemporaryDirectory(dir=DIR / "run", prefix="trial-") as out, variants.install(self.mode), hooks(g.profile),no_expert:
            self.trainer()(cfg, 1, Path(out), updates=g.ck * 2500 + g.n, steps=g.steps, checkpoints=False, log_every=1)
        assert len(self.rows) == g.n
        s = g.skip
        x = np.array([a["seconds"] for a in self.rows[s:]])
        pace = round(x.mean() * 64 / g.steps, 5)
        self.info.update(
            mean=x.mean(),
            std=x.std(),
            median=np.median(x),
            normalized=pace,
            warm_n=len(x),
            end_epoch=time.time(),
            steps=self.rows,
            profile=summed(self.details[s:]),
            device_after=thermal(),
        )
        print("trial", WORLD, self.mode, pace, "s/1024", flush=True)
        return self.info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["base"])
    p.add_argument("--ck", type=int, default=2)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--skip", type=int, default=2)
    p.add_argument("--steps", type=int, choices=[64, 256], default=64)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--eye-cost", choices=["actual", "shadow", "candidate"], default="actual")
    p.add_argument("--quality", type=int, default=0)
    p.add_argument("--cap", type=float, default=5.02, help="allocator budget in GiB")
    args = p.parse_args()
    assert 0 <= args.skip < args.n and "/" not in args.out
    if args.dry:
        x = Trial.__new__(Trial)
        x.mode = args.modes[0]
        x.trainer()
        with variants.install(x.mode):
            pass
        print("training source OK")
        return
    ref = {} if args.compare else None
    assert not args.compare or args.modes[0] in ("base", "world")
    dest = DIR / (args.out + ".json")
    result = []
    samples = []
    free, total = torch.cuda.mem_get_info()
    limit = min(args.cap * 2**30, free - 0.30 * 2**30)
    assert limit >= 3.95 * 2**30
    print("budget GiB", limit / 2**30)
    torch.cuda.set_per_process_memory_fraction(limit / total)
    for tag in args.modes:
        gc.collect()
        trial = Trial(args, tag, ref)
        result.append(trial.run())
        for x, y in zip(result[0]["steps"], result[-1]["steps"]):
            for field in ["u", "history", "reward_seq", "action", "rng", "draw", "lessons"]:
                assert x[field] == y[field], (field, x[field], y[field])
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False, indent=1))
        tmp.replace(dest)
        if args.quality:
            samples.append(trial.snapshot)
        del trial
    if args.quality:
        with torch.no_grad():
            del ref
            gc.collect()
            torch.cuda.empty_cache()
            import quality

            quality.evaluate(samples, args.out, args.quality)


if __name__ == "__main__":
    main()

"""AP1.6 on relative movement + RGB. A scoped adaptation of the staged trainer.
The module has no launch entry point and owns no production output directory.
"""

from pathlib import Path
import sys
import gc
import contextlib
import hashlib
from unittest.mock import patch
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
W = HERE.parent / "20261228_camera_world"
V = HERE.parent / "20261228_maze_clock"
sys.path[:0] = [str(W), str(V)]
import scaled_live as L
import end_check as E
import scale, stable, stream_rgb, work_order, chronology, bundle, pool, replay, pilot, margin
from runtime import B, TR, M, D, FAST, configuration, variants, install, verify_parent
from end_check import PE
import session as S
import release as exam
import monitor as meter
from saccade import predictive_eye

assert TR.D is D and PE is predictive_eye
assert Path(exam.__file__).parent == Path(meter.__file__).parent == W
assert Path(M.__file__).parent == B.PACKAGE
METHOD = "ordered-rgb-camera-review-2"


def recipe():
    cfg = configuration()
    assert cfg["data"]["streams"] == 16 and cfg["data"]["chunk_steps"] == [64, 256]
    cfg["implementation"].update(
        arm=HERE.name,
        method=METHOD,
        learner=E.A.GROUP,
        confidence="shadow",
        displacement="recorded before observation",
    )
    cfg["camera"] = dict(
        strength=[0.0, 0.0, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06] * 2,
        noise_ramp=205,
        rate=0.001,
        calibration="separate stationary evaluation",
        matched_samples=2048,
        visible=12,
        settle=128,
    )
    cfg["data"]["channels"] = 3
    cfg["p1"]["out_dir"] = str((HERE / "run").relative_to(ROOT))
    return cfg


def rehearse(full_checks=False):
    cfg = recipe()
    cfg["implementation"]["rehearsal"] = True
    # 16 short updates cross the first episode boundary. The next step is
    # a long one. Keep both real release comparisons if time permits.
    cfg["p1"].update(frames=32768, checkpoint_every_fraction=0.5)
    cfg["optimizer"]["warmup_frames"] = 4096
    cfg["shortcut"]["bootstrap_start"] = 8
    cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 4096)
    eye = cfg["fixation"]["predictive_eye"]
    eye.update(label_after_frames=0, bootstrap_sites=32, bootstrap_steps=32)
    if not full_checks:
        cfg["implementation"]["test_mazes"] = 4
        cfg["p1"]["monitor"]["windows"] = 256
        eye["release"].update(windows=8, draws=2)
    return cfg


def identity(cfg):
    src = TR.run_provenance(cfg)
    # Cover the actual dependency chain. Pin the original camera math,
    # loaded by the experiment from its git object, and Mamba's derivative.
    sealed = pilot.hashes()
    for name, digest in sealed.items():
        if name.startswith("artifacts/"):
            src["source_sha256"][name] = digest
        else:
            src["source_sha256"]["camera/" + name] = digest
    paths = [
        Path(__file__),
        Path(stable.ordered.ops.__file__),
        *[
            W / p
            for p in (
                "active.py",
                "bundle.py",
                "chronology.py",
                "end_check.py",
                "instant.py",
                "lagged.py",
                "local.py",
                "live.cu",
                "keep.py",
                "pilot.py",
                "pool.py",
                "margin.py",
                "quick_live.py",
                "replay.py",
                "scale.py",
                "scaled_live.py",
                "session.py",
                "stable.py",
                "stream_rgb.py",
                "release.py",
                "monitor.py",
                "expected.py",
                "adaptive.py",
                "exercise_time.py",
                "ordered.py",
            )
        ],
        V / "work_order.py",
        *[
            W.parent / "20261228_sensed_place" / p
            for p in ("data_view.py", "view_model.py", "optics.py", "combined.py")
        ],
    ]
    import cv2

    for f in paths:
        src["source_sha256"][str(f.resolve().relative_to(ROOT))] = TR.file_sha256(f)
    src["source_sha256"]["run/layout"] = hashlib.sha256((METHOD + str(cv2.__version__)).encode()).hexdigest()
    return src


def make(cfg):
    model = M.M0(cfg)
    # Preserve the learner's stream of random numbers when adding the camera.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(711)
        model.sensor = scale.Scalar()
    assert model.sensor.mode == "off"
    assert not any(k.startswith("motor.") for k in model.state_dict())
    return model


def optimizer(net, cfg):
    opt = pilot.schedule(net, cfg)
    for g in opt.param_groups:
        g["lr_scale"] = g["maximum"] / cfg["optimizer"]["lr"]
    assert set(map(id, net.parameters())) == {id(v) for g in opt.param_groups for v in g["params"]}
    return opt


class Engine:
    def __init__(self):
        self.context = None
        self.outgoing = []
        self.collect = margin.Periodic()
        self.projections = [0, 0]

    def bind(self, net, cfg, store):
        assert store.world.shape == (16, 1265)
        store.ROWS = dict(store.ROWS, camera_var=0.0004)
        store.camera_var = torch.full(store.world.shape, 0.0004, device=store.world.device)
        store.first_observation = 8
        self.net = net
        self.cfg = cfg
        self.store = store
        self.history = S.initial(16, store.world.device)
        self.live = None

    def close(self):
        if self.context is not None:
            self.context.close()
            self.context = None
            self.live = None

    def enter(self):
        if self.context is not None:
            return
        self.context = contextlib.ExitStack()
        use = self.context.enter_context
        use(stable.use())
        use(L.use("frozen"))
        use(patch.object(scale.Scalar, "mode", "off"))
        use(E.world("learn"))  # exclude the old shadow shortcut, even if no eye has passed
        use(stream_rgb.use())
        use(work_order.active("global"))
        use(pool.shared())
        use(replay.use(shared=True))
        use(patch.object(S, "prepare", E.coherent()))
        # It is easy to patch the wrong checkpoint call and silently
        # measure no reuse. Count the actual matmuls and reuses in this graph.
        project = E.keep.Down.forward

        def call(ctx, x, w, slot):
            self.projections[int(bool(slot))] += 1
            return project(ctx, x, w, slot)

        use(patch.object(E.keep.Down, "forward", staticmethod(call)))
        self.live = L.Live(self.net, True)

    def acquire(self, streams, length, index):
        self.enter()
        if index % 8 == 0:
            self.collect.collect()
        tape = streams.next(length)
        self.projections = [0, 0]
        self.index = index
        self.width = length
        law = self.cfg["camera"]
        strength = np.array(law["strength"]) * min(1.0, (index + 1.0) / law["noise_ramp"])
        tape, self.ref = S.instrument(tape, self.store.world.device, strength, 1254 + index)
        tape["position"] = np.zeros((*tape["world"].shape, M.SP.SIZE), np.float32)
        tape["position"][..., -3:] = tape["felt"][..., :3]
        if self.store.t + length > 1265:
            self.store.first_observation = 0
        self.store.room(length, 8)
        assert not self.outgoing
        return tape

    def prepare(self, controller, chunk, streams, carry, cache, record, frames, index):
        assert self.index == index
        with torch.no_grad(), self.live.watch(), bundle.use(skip_loss=True):
            self.live.init(dict(chunk), self.ref, dict(h=self.history, store=self.store), index * 1000)
            controller.prepare(chunk, streams, carry, cache, record, frames, index)
            if self.live.now:
                assert self.live.now == self.width
                self.live.close(chunk)
            else:
                assert not controller.served_version
                self.live.span = None
                self.live.frozen = None

    def terms(self, rows, net, chunk, carry, cache, cfg, boot, idx, record, store, gaze_credit=None):
        # A single authorized prior is used across the entire long update.
        # A working copy publishes and revises the past every 64 observations.
        diagnostic = rows is None
        s = slice(0, 1) if diagnostic else slice(int(rows[0]), int(rows[-1]) + 1)
        store.source_rows = s
        history = L.portion(dict(h=self.history), s)
        ref = self.ref[s, : len(chunk["first"][0]) - 8]
        # The checkpoint closure owns the retained output until backward.
        # Leave the single-lane diagnostic pass unchanged.
        cache_output = not diagnostic and self.width == 256
        with bundle.use(), E.keep.projections() if cache_output else contextlib.nullcontext():
            pub = chronology.Publication(net, chunk, history, ref, store, idx * 1000, True)
            net.current_segment = pub
            try:
                with pub.active():
                    costs, nxt, c, r = TR.p1_losses(
                        net, chunk, carry, cache, cfg, boot, idx, record, store, gaze_credit=gaze_credit
                    )
                costs["location"], costs["photometry"] = pub.supervision()
                if not diagnostic:
                    pub.save()
                    self.outgoing.append(pub.next)
                return costs, nxt, c, r
            finally:
                del net.current_segment

    def learn(self, controller, n):
        count = 8 * self.cfg["data"]["accumulate_at_256"] if self.width == 256 else 0
        assert self.projections == [count, count], (self.width, self.projections)

        def join(xs):
            if isinstance(xs[0], tuple):
                return tuple(join(v) for v in zip(*xs))
            return torch.cat(xs)

        cls = type(self.outgoing[0])
        self.history = cls(*(join(group) for group in zip(*(vars(h).values() for h in self.outgoing))))
        self.outgoing.clear()
        assert len(self.history.center) == 16
        with self.live.teach():
            controller.learn(n)

    def export(self):
        assert not self.outgoing
        return dict(
            format=METHOD, items=tuple(vars(self.history).values()), floor=self.store.first_observation
        )

    def load(self, data):
        from lagged import History

        if data["format"] != METHOD:
            raise ValueError("different camera version")
        items = data["items"]
        self.history = (History if len(items) > 5 else S.History)(*items)
        self.store.first_observation = data["floor"]

    def store_rows(self):
        # Do not let serialization silently change the sampling distribution.
        s = self.store
        return {**{k: getattr(s, k)[:, : s.t].cpu() for k in s.ROWS}, "value": s.value[:, :, : s.t].cpu()}

    def suspend(self, controller):
        if self.live is not None:
            self.close()
        # CUDA graphs refer to the private sensor buffers. Re-capture
        # after qualification rather than reusing the previous attachments.
        for key in ("buffers", "output", "_qs_state", "_qs_uniform", "_look_pairs"):
            if key in vars(controller.rollout):
                delattr(controller.rollout, key)
        controller.rollout.graph = None
        gc.collect()
        torch.cuda.empty_cache()

    def release(self, controller, net, eps, frames):
        self.suspend(controller)
        cfg = self.cfg
        fit = cfg["fixation"]["predictive_eye"]["release"]
        assert fit["warm"] + fit["looks"] <= 64
        # Each evaluation window has an empty prior. Since no preceding
        # sensor statistic is available within a window, scale is one.
        state = exam.Empty(net, fit["warm"])
        observe = PE.Trace.before

        def start(trace, t, carry, pred):
            state.stage(trace, t)
            return observe(trace, t, carry, pred)

        grade = variants.replacement(
            PE.qualify,
            [
                ('                d["first"][:,0]=True', "                d=state.record(d)"),
                (
                    "                    choice,b_=choice[:,:-1]",
                    '                    state.phase="judge"\n                    choice,b_=choice[:,:-1]',
                ),
            ],
            state=state,
        )
        take = cfg["implementation"].get("test_mazes", len(eps))
        if take * fit["windows"] < cfg["data"]["streams"]:
            raise ValueError("The rehearsal requires at least one complete release batch.")
        old = net.training
        with (
            install(FAST),
            patch.object(PE, "qualify", grade),
            patch.object(PE.Trace, "before", start),
            patch.object(scale.Scalar, "noise", scale.Physical.noise),
            patch.object(scale.Scalar, "update", scale.Physical.update),
            patch.object(scale.Scalar, "compare", exam.nothing),
            exam.readings.evaluation("base", "reuse"),
        ):
            holder = net.belief.recollection.register_forward_hook(state.hear)
            try:
                return controller.release(net, eps[:take], frames)
            finally:
                holder.remove()
                net.train(old)

    @torch.no_grad()
    def monitor(self, model, cfg, episodes):
        assert self.context is None
        tokens = []

        def capture(_, x, vis):
            p = vis.p
            tokens.append(p[:, ::8].reshape(-1, p.size(-1)).detach().float())

        # Match the parent's peripheral summary and same timed panel,
        # replacing replay with the chronological versioned camera.
        def run(net, cfg, lives, n_windows):
            take = cfg["implementation"].get("test_mazes")
            hold = model.perception.register_forward_hook(capture)
            scheduled = variants.replacement(
                meter.read, [("256 if probe else 2000", 'cfg["p1"]["monitor"]["windows"]')]
            )
            try:
                with scale.use("off"):
                    out = scheduled(net, cfg, limit=take)
            finally:
                hold.remove()
            ev = torch.linalg.eigvalsh(torch.cov(torch.cat(tokens).T)).clamp(min=0)
            return dict(
                g1=out["loss"],
                g1_by_level=out["levels"],
                levels=[j / 8 for j in range(8)],
                windows=out["windows"],
                periphery_effective_rank=float(ev.sum() ** 2 / ev.square().sum().clamp_min(1.0e-10)),
            )

        assert len(cfg["data"]["corpora"]) == 1
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), patch.object(TR, "_read", run):
            return TR.monitor(model, cfg, episodes)


def bind(engine):
    # Every source substitution asserts its original call and multiplicity.
    # The gradient flow, original logs and the learner's randomness stay in p1.
    origin = TR.p1
    diagnostics = variants.replacement(
        TR.encoder_diagnostics,
        [("terms = p1_losses(model, bounded,", "terms = engine.terms(None,model, bounded,")],
        engine=engine,
    )
    training = variants.replacement(
        origin,
        [
            ("model = M.M0(cfg).to(dev)", "model = make(cfg).to(dev)"),
            (
                'opt = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])',
                "opt = optimizer(model,cfg)",
            ),
            (
                'latest = out_dir / "latest.pt"',
                'engine.bind(model,cfg,place)\n    latest = out_dir / "latest.pt"',
            ),
            ('place.load(ck["place"])', 'place.load(ck["place"])\n        engine.load(ck["camera"])'),
            ('"place": place.state(P)', '"place": engine.store_rows(),"camera":engine.export()'),
            (
                "chunk = streams.next(S)\n        place.room(S, P)",
                'chunk = engine.acquire(streams,S,st["update"])',
            ),
            ("controller.prepare(chunk,", "engine.prepare(controller,chunk,"),
            ("= p1_losses(\n                model,", "= engine.terms(rows,\n                model,"),
            (
                '+ terms["distance"]) / micro',
                '+ terms["distance"] + terms["location"] + terms["photometry"]) / micro',
            ),
            ("controller.learn(observed)", "engine.learn(controller,observed)"),
            (
                '"peak_gib": torch.cuda.max_memory_allocated()',
                '"retained_projections": engine.projections, "peak_gib": torch.cuda.max_memory_allocated()',
            ),
            ("controller.release(model, single,", "engine.release(controller,model,single,"),
            (
                'mon = monitor(model, cfg, split["monitor"])\n        model.load_state_dict(keep)',
                'mon = engine.monitor(model, cfg, split["monitor"])\n        model.load_state_dict(keep)',
            ),
            (
                '            mon = monitor(model, cfg, split["monitor"])',
                '            mon = engine.monitor(model, cfg, split["monitor"])',
            ),
        ],
        make=make,
        optimizer=optimizer,
        engine=engine,
        encoder_diagnostics=diagnostics,
        run_provenance=identity,
    )
    return training


def train(cfg, destination, updates=None):
    """Train under the review configuration. Commands are limited to the rehearsal by check.py."""
    from runtime import check

    check()
    validate(cfg)
    if not cfg["implementation"].get("rehearsal"):
        raise RuntimeError("Only the bounded rehearsal is exposed in this experiment")
    if destination.resolve().parent.parent != (HERE / "run").resolve():
        raise ValueError("Expected an isolated rehearsal's private output")
    torch.cuda.set_per_process_memory_fraction(0.868)
    engine = Engine()
    try:
        return bind(engine)(cfg, 1, destination, updates=updates, checkpoints=True, log_every=1)
    finally:
        engine.close()


def validate(cfg):
    verify_parent()
    assert cfg["implementation"]["method"] == METHOD
    assert cfg["implementation"]["confidence"] == "shadow" and cfg["data"]["channels"] == 3
    assert cfg["camera"] == recipe()["camera"]
    if cfg["implementation"].get("rehearsal"):
        assert cfg in [rehearse(), rehearse(True)]
    else:
        assert cfg == recipe()
    assert cfg["data"]["context_prefix"] == 8
    assert cfg["data"]["streams"] == 16 and cfg["data"]["chunk_steps"] == [64, 256]
    assert cfg["fixation"]["predictive_eye"]["learned_share"] == 0.8
    assert cfg["p1"]["frames"] % 8192 == 0


def inspect_state(cfg, path):
    sample = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    TR.validate_resume(sample, cfg, 1, identity(cfg))
    assert sample["camera"]["format"] == METHOD
    assert "camera_var" in sample["place"]
    assert any(k.startswith("sensor.") for k in sample["model"])
    assert not any(k.startswith("motor.") for k in sample["model"])
    return sample

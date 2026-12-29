"""Disposable full-step duration. No checkpoint, no change to release or serving.
The bootstrap teacher's other choices keep the staged factual-world place read.
The changed look updates the whole belief including the three location messages.
"""

import tempfile
import contextlib
import gc
import json
import time
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import exercise_time as A
import session as S
import replay
import pool
import keep
import bundle
import active
import chronology
from runtime import TR, M, check, variants, FAST, install, optimized
from place_ref import choice
from saccade import gaze_credit as GC, predictive_eye as PE
from look_guard import loan
from measure import telemetry

HERE = Path(__file__).parent.resolve()


class Live(active.Capture):
    def init(self, *args):
        super().init(*args)
        self.wanted = None
        self.saved = []
        self.frozen = None

    def before(self):
        super().before()
        if self.wanted is not None:
            self.saved.extend([tuple(x[row : row + 1].clone() for x in self.static) for row in self.wanted])
            self.wanted = None

    @contextlib.contextmanager
    def watch(self):
        orig = GC.Credit.before

        def capture(c, j, *a):
            self.wanted = np.sort(c.by_step[j]) if j in c.by_step else None
            return orig(c, j, *a)

        with self.active(), patch.object(GC.Credit, "before", capture):
            yield

    def close(self, chunk):
        poses = self.span.positions({})["position"]
        chunk["position"] = poses.detach().cpu().numpy()
        if self.saved:
            self.frozen = tuple(torch.cat(v) for v in zip(*self.saved))
        self.saved = []
        self.span = None
        self.chart = []
        self.c = None

    @contextlib.contextmanager
    def teach(self):
        if self.frozen is None:
            yield
            return
        run = GC.scores
        raw = self.static

        def credit(net, cfg, obs, c, r, s, rows, t, windows, *args, **kw):
            num = windows.shape[1]
            # Keep the program's original pairing of trials and evidence.
            self.static = tuple(q.repeat_interleave(num, 0) for q in self.frozen)
            assert len(self.static[0]) == len(rows) * num
            self.keep = None
            try:
                return run(net, cfg, obs, c, r, s, rows, t, windows, *args, **kw)
            finally:
                self.static = raw

        # Trial states are not part of the live CUDA graph. Protect its
        # output aliases across teacher calls.
        before = self.keep
        hook = self.model.belief.recollection.register_forward_hook(self.hear)
        try:
            with patch.object(GC, "scores", credit):
                yield
        finally:
            hook.remove()
            self.keep = before
            self.frozen = None


def state_group(value, idx):
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(state_group(v, idx) for v in value)
    return value[idx]


def portion(book, rows):
    h = book["h"]
    return S.History(*(state_group(x, rows) for x in vars(h).values()))


def build_pilot(net):
    data = torch.load(HERE / "run" / "pilot.pt", map_location="cpu", weights_only=False, mmap=True)
    net.load_state_dict(data["model"])


def init(path, seed, use_pilot):
    net, cfg, _, book, streams = A.build("cuda", 16, cap=1265)
    if use_pilot:
        build_pilot(net)
    cfg["fixation"]["predictive_eye"]["label_after_frames"] = 0
    net.belief.recollection.room = 1265
    # Full release cost and real qualification are measured separately on
    # the exact arm. Force the active path only in this disposable clock.
    eye = PE.Controller(net, cfg, path, torch.device("cuda"), seed)
    old = loan(4)
    eye.candidate.load_state_dict(old["candidate"])
    eye.published.load_state_dict(old["candidate"])
    eye.mixture.fill_(0.8)
    for k in ("mean", "std", "scale"):
        getattr(eye, k).copy_(old[k])
    eye.served_version = eye.version = old["version"]
    eye.initialized = True
    eye.anchor = old["anchor"]
    assert eye.anchor[0].shape == (608, 49, 512)
    opt = torch.optim.AdamW(
        net.param_groups(), lr=1.0e-5, betas=cfg["optimizer"]["betas"], eps=cfg["optimizer"]["eps"]
    )
    return net, cfg, book, streams, eye, opt


def chronology_step(net, book, ctrl, opt, cfg, streams, sensor, raw, SZ, idx, flavor, frames=None):
    place = book["store"]
    fields = net.denoiser.place.fields
    cache = book["cache"]
    if place.t + SZ > 1265:
        place.room(SZ, 8)
        place.first_observation = 0
    phase = ctrl._phase
    fields.join(0 if phase in ("start", "learn", "bootstrap") else 25_600_000)
    chunk, ref = S.instrument(raw, cache.device, 0.05, 1254 + idx)
    chunk["position"] = np.zeros((*chunk["felt"].shape[:2], M.SP.SIZE), np.float32)
    chunk["position"][..., -3:] = chunk["felt"][..., :3]
    with torch.no_grad(), TR.autocast(cache.device, cfg):
        now = {
            k: torch.as_tensor(chunk[k][:, 7:9], device=cache.device)
            for k in ("reward", "terminated", "first", "valid", "prev_action")
        }
        net.denoiser.place.settle(
            place, now, 1, net.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1])
        )
        past = net.belief.recollection.past(place, 1265)
        served = (*book["carry"][:-1], past)
    with torch.no_grad(), sensor.watch(), bundle.use(skip_loss=True):
        sensor.init(dict(chunk), ref, book, idx * 1000)
        ctrl.prepare(
            chunk, streams, served, cache, book["record"], SZ * 16 * idx if frames is None else frames, idx
        )
        if sensor.now:
            assert sensor.now == SZ
            sensor.close(chunk)
        else:
            assert not ctrl.served_version
            sensor.span = None
            sensor.frozen = None
    del past, served
    place_after = []
    micro = 2 if SZ == 64 else 8
    opt.zero_grad(set_to_none=True)
    boot = TR.bootstrap_rows(cfg, 1, idx)
    fields.watching = True
    losses = []
    for rows in np.array_split(np.arange(16), micro):
        sl = slice(rows[0], rows[-1] + 1)
        mine = place.lanes(sl)
        mine.source_rows = sl
        # lanes() maps all registered row fields, including camera_var.
        assert mine.camera_var.shape[0] == len(rows)
        c = TR.D.select(chunk, rows)
        with bundle.use() if flavor in ("bundle", "keep", "rapid", "retained") else contextlib.nullcontext():
            packet = chronology.Publication(net, c, portion(book, sl), ref[sl], mine, idx * 1000, True)
            net.current_segment = packet
            try:
                with packet.active():
                    terms, cnew, cache[rows], book["record"][rows] = TR.p1_losses(
                        net,
                        c,
                        M.carry_rows(book["carry"], rows),
                        cache[rows],
                        cfg,
                        boot[rows],
                        idx + (5000 if phase == "full" else 0),
                        book["record"][rows],
                        mine,
                        gaze_credit=ctrl.capture(rows),
                    )
                pos, photo = packet.supervision()
                objective = (
                    net.harmoniser(TR.groups(terms))
                    + terms["noise"]
                    + terms["movement"]
                    + terms["distance"]
                    + pos
                    + photo
                ) / micro
                fields.felt.clear()
                objective.backward()
                packet.save()
                place_after.append(packet.next)
                M.carry_put(book["carry"], rows, cnew)
                losses.append([terms["g1"].detach().item(), pos.item(), photo.item()])
            finally:
                del net.current_segment
        del packet, terms, objective, cnew, mine, pos, photo, c

    def join(xs):
        if isinstance(xs[0], tuple):
            return tuple(join(x) for x in zip(*xs))
        return torch.cat(xs)

    book["h"] = S.History(*(join([getattr(q, k) for q in place_after]) for k in vars(book["h"])))
    fields.publish()
    place.t += SZ
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    with sensor.teach():
        ctrl.learn(int(chunk["valid"][:, 8:].sum()))
    opt.step()
    return dict(
        objectives=np.mean(losses, 0).tolist(),
        norm=float(gn),
        version=ctrl.version,
        labels=ctrl.labelled,
        head_updates=ctrl.updates,
        rows=ctrl.trace_rows,
        cursor=place.t,
    )


def coherent():
    # Draw one 16-lane sample on every placement query, selecting its slice
    # in the backward batch. The number of calls and the tape seed thus
    # agree with acquisition irrespective of the microbatch width.
    return variants.replacement(
        S.prepare,
        [
            (
                "    slot = torch.randint(81, (n, rows), device=device, generator=random)",
                """    index=getattr(store,"source_rows", slice(None))
    slot=torch.randint(81,(16,rows),device=device,generator=random)[index]""",
            ),
            (
                "h = torch.randint(loaded, (n, rows), device=device, generator=random)",
                "h=torch.randint(loaded,(16,rows),device=device,generator=random)[index].clone()",
            ),
            (
                "torch.rand((n, t, 81), generator=random, device=device)",
                "torch.rand((16,t,81),device=device,generator=random)[index]",
            ),
        ],
    )


@contextlib.contextmanager
def world(phase):
    # In shadow we charge a full look pass on each teaching update. The
    # early uniform shortcuts are intentionally excluded for this clock.
    if phase in ("start", "learn", "bootstrap"):
        with install(FAST.replace("+shadow", "")), optimized(A.GROUP), S.routed(True, True), choice("fast"):
            yield
    else:
        with A.context("cuda"):
            yield


def run(name, length=64, number=16, warm=4, flavor="basic", phase="full"):
    import work_order
    import stream_rgb

    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.868)
    length, number, warm = int(length), int(number), int(warm)
    log = []
    boot = "fresh" in name
    with tempfile.TemporaryDirectory(dir=HERE / "run", prefix="sessions-") as tmp, telemetry(True) as hw:
        net, cfg, book, streams, eye, opt = init(Path(tmp), 1, not boot)
        live = Live(net, True)
        assert phase in ("start", "learn", "middle", "full", "bootstrap")
        if phase == "bootstrap":
            eye = PE.Controller(net, cfg, Path(tmp), torch.device("cuda"), 1)
        eye._phase = phase
        if phase in ("start", "learn", "bootstrap"):
            eye.served_version = 0
            eye.mixture.zero_()
            if phase == "start":
                eye.settings["label_after_frames"] = 786432
        with (
            world(phase),
            stream_rgb.use() if flavor in ("rapid", "retained") else contextlib.nullcontext(),
            work_order.active("global" if flavor in ("rapid", "retained") else None),
            contextlib.nullcontext() if flavor == "legacy" else pool.shared(),
            replay.use(shared=True),
            keep.projections() if flavor in ("keep", "retained") else contextlib.nullcontext(),
            patch.object(S, "prepare", coherent()),
        ):
            for i in range(number):
                t_collect = time.monotonic()
                if i % 8 == 0:
                    gc.collect()
                torch.cuda.synchronize()
                time0 = time.monotonic()
                raw = streams.next(length)
                st = chronology_step(net, book, eye, opt, cfg, streams, live, raw, length, i, flavor)
                torch.cuda.synchronize()
                st.update(
                    seconds=time.monotonic() - time0,
                    collect=time0 - t_collect,
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                    held=torch.cuda.memory_allocated() / 2**30,
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                )
                print(
                    name,
                    i,
                    round(st["seconds"], 4),
                    st["labels"],
                    round(st["peak"], 3),
                    st["objectives"],
                    flush=True,
                )
                assert np.isfinite(st["objectives"]).all() and np.isfinite(st["norm"])
                assert st["labels"] == (0 if phase == "start" else ((i + 1) * length * 16 // 4096) * 16)
                log.append(st)
    if phase == "bootstrap" and number >= 152:
        assert eye.initialized and eye.labelled >= 600 and eye.updates >= 700
    valid = log[warm:]
    mean = np.mean([q["seconds"] for q in valid])
    results = dict(
        phase=flavor,
        stage=phase,
        length=length,
        n=number,
        warm=warm,
        peak=log[-1]["peak"],
        mean=mean,
        times=log,
        hardware=hw,
    )
    (HERE / (name + ".json")).write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    print(name, round(mean, 4), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

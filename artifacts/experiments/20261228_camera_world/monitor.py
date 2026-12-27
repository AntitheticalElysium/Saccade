"""The same monitor windows and noise levels with an estimated camera.
Score each target before the next map revision. No oracle geometry in playback.
The full 48 episodes have equal length 1,001 here.
"""

from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import sys
import inspect
import json
import time
from dataclasses import replace
from unittest.mock import patch

import exercise_time as A
import session as S
import bundle
import chronology
from runtime import TR, M, D, check, FAST, install, optimized
import place_ref
import readings

HERE = Path(__file__).parent.resolve()


def case(model, cfg, x, eps, plan, dev, start=None):
    m = cfg["p1"]["monitor"]
    tc = cfg["shortcut"]["context_signal"]
    k = cfg["shortcut"]["k_max"]
    p = 8
    b = len(plan)
    n = plan[0].length
    assert all(q.length == n and len(q.group) == 1 for q in plan)
    fixed = [
        [
            (
                int(q.name),
                1,
                j,
                *D.fixation_prior(np.random.default_rng([m["fixed_fixation_seed"], int(q.name), j]), ()),
            )
            for j in range(n)
        ]
        for q in plan
    ]
    raw = D.gather(eps, fixed, None)
    del raw["position"]
    raw["frames"] = raw["frames"][..., :3].copy()
    if start is not None:
        raw["frames"][:, start:] = 255 - raw["frames"][:, start:]
    c = TR.tensors(raw, dev)
    c["position"] = torch.zeros(b, n, M.SP.SIZE, device=dev)
    c["position"][..., -3:] = c["felt"][..., :3]
    parts, states, rin = [], [], []
    hidden = model.record.zero(b, dev)
    depth = []
    for j in range(0, n, 128):
        sl = slice(j, j + 128)
        seen = model.perception(c["frames"][:, sl], c["fixation"][:, sl])
        plain, after = model.record.scan(seen.p, c["first"][:, sl], hidden)
        hidden = after[:, -1].clone()
        states.append(model.belief.percept_embed(seen, after))
        rin.append(plain.bfloat16().cpu())
        parts.append(seen.parts())
        with torch.autocast("cuda", enabled=False):
            z = bundle.pack(c["frames"][:, sl]) / 255.0
            sizes = model.sensor.dnn(z.flatten(0, 1)).unflatten(0, (b, z.shape[1]))
            depth.append(sizes[:, :, 1::3, 1::3].flatten(2))
    c.pop("frames")
    c["frames"] = c["first"]  # only for the signature of the prepared depth lookup
    opaque = M.Percept(*(torch.cat(v, 1) for v in zip(*parts)), c["fixation"])
    reads, emb, depths = torch.cat(rin, 1), torch.cat(states, 1), torch.cat(depth, 1)
    del states, parts, rin
    noise = [
        torch.Generator(dev).manual_seed(m["fixed_noise_seed"] * 1000003 + r.name * 4099 + 4098) for r in plan
    ]
    place = model.denoiser.place
    store = place.store(b, n + p, dev, blank=p)
    store.first_observation = p
    store.camera_var = torch.full((b, n + p), 0.0004, device=dev)
    h = S.initial(b, dev)
    carry = model.belief.initial(b, dev)
    prior = []
    final = emb.new_zeros((b, 1, 256))
    scores = defaultdict(lambda: None)
    # Grade against the store available before the backward revision
    # at the end of this span, including earlier raw samples of this span.
    for a in range(0, n, 64):
        end = min(n, a + 64)
        sl = slice(a, end)
        if a:
            right = {
                key: c[key][:, a - 1 : a + 1]
                for key in ("reward", "terminated", "first", "prev_action", "valid")
            }
            place.settle(
                store,
                right,
                1,
                model.outcome.surprise(final[:, 0], right["reward"][:, 1], right["terminated"][:, 1]),
            )
        j = torch.arange(a - p, end, device=dev)
        legal = j >= 0
        j = j.clamp(min=0)
        tape = {key: v[:, j] for key, v in c.items()}
        tape["valid"] &= legal[None]
        part = M.Percept(*(v[:, sl] for v in (*opaque.parts(), opaque.fix)))

        def prepared(*args, sl=sl):
            return depths[:, sl], depths.new_zeros(())

        with patch.object(model.sensor, "observe", prepared), torch.autocast("cuda", enabled=False):
            event = S.Segment(model, tape, h, c["felt"][:, sl, :3], store, a + 691, True)
            event.frag = part.p
            event.keys(part.p)
        past = model.belief.recollection.past(store)
        toks = model.belief.tokens(
            emb[:, sl], *(c[j][:, sl] for j in ("reward", "terminated", "action", "felt"))
        )
        fresh = c["first"][:, sl]
        with event.active():
            y, carry = model.belief(
                toks, (*carry[:-1], past), fresh.long().cumsum(1).repeat_interleave(2, 1), fresh=fresh
            )
        predicted = torch.cat([final.to(y.dtype), y[:, 1::2][:, :-1]], 1) * (~fresh)[..., None]
        prior.append(predicted)
        final = y[:, -1:]
        t = event.positions(tape)
        c["position"][:, sl] = t["position"][:, p:]
        surprise = model.outcome.surprise(predicted, c["reward"][:, sl], c["terminated"][:, sl])
        run = place.run(store, part, t, p, y[:, ::2], surprise, True)
        hist = torch.cat(prior[-2:], 1)[:, j - max(0, a - 64)]
        z = x["context_draw"]([v[:, j] for v in opaque.parts()], [len(j)] * b, tc / k, noise)
        code = torch.full(
            (b, len(j)), M.shortcut_code(tc, k.bit_length() - 1, k), device=dev, dtype=torch.long
        )
        model.denoiser(
            z,
            code,
            t["prev_action"],
            (model.belief.memory(hist), reads[:, j.cpu()].to(dev)),
            t["fixation"],
            t["episode"],
            t["valid"],
            t["position"],
            run,
        )
        store.t += end - a
        selected = [replace(q, picks=[u for u in q.picks if a <= u[-1] < end]) for q in plan]
        x["grade"](scores, model, cfg, c, opaque, reads, torch.cat(prior, 1), store, selected, 16, dev)
        store.t -= end - a
        event.save()
        chronology.settle(store, h, t, event)
        h = event.next
        store.t += end - a
    return scores


@torch.no_grad()
def read(net, cfg, limit=None, probe=False, batch=8):
    eps = D.load_split(cfg)["monitor"]
    if limit:
        eps = eps[:limit]
    x = inspect.unwrap(readings.batch_mon().__call__).__globals__
    shots, n = x["schedule"](eps, cfg["p1"]["monitor"], 8, 256 if probe else 2000)
    dev = torch.device("cuda")
    net.eval()
    values = {}
    blocks = []
    changed = None
    with (
        install(FAST),
        optimized(A.GROUP),
        place_ref.choice("fast"),
        S.routed(True, True),
        TR.autocast(dev, cfg),
    ):
        for a in range(0, len(shots), batch):
            plan = shots[a : a + batch]
            begin = time.monotonic()
            small = case(net, cfg, x, eps, plan, dev)
            values.update(small)
            torch.cuda.synchronize()
            blocks.append(time.monotonic() - begin)
            print(
                "episodes", a + len(plan), "time", round(sum(blocks), 2), "windows", len(values), flush=True
            )
            if probe:
                moved = case(net, cfg, x, eps, plan, dev, 526)
                t = {row[0]: row[-1] for s in plan for row in s.picks}
                err = {i: float((small[i] - moved[i]).abs().max()) for i in small}
                changed = [
                    max(v for i, v in err.items() if t[i] < 526),
                    max(v for i, v in err.items() if t[i] >= 526),
                ]
                assert changed[0] < 0.00002 and changed[1] > 0.0001, changed
    assert len(values) == n
    loss = torch.stack([values[i] for i in range(n)])
    assert loss.shape == (n, 8) and loss.isfinite().all()
    return dict(
        episodes=len(eps),
        seconds=sum(blocks),
        windows=n,
        levels=loss.mean(0).tolist(),
        loss=float(loss.mean()),
        perturbation=changed,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        blocks=blocks,
    )


if __name__ == "__main__":
    check()
    torch.cuda.set_per_process_memory_fraction(0.865)
    TR.pin_kernels()
    src = torch.load(HERE / "run" / "pilot.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg = src["cfg"]
    model = M.M0(cfg)
    model.sensor = S.Camera()
    model.load_state_dict(src["model"])
    model.cuda().eval()
    model.denoiser.place.fields.watching = False
    mode = sys.argv[1]
    result = read(model, cfg, 4 if mode.endswith("check") else None, mode.endswith("check"))
    (HERE / (mode + ".json")).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(result)

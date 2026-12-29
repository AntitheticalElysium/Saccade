"""Matched CPU observations into the actual 4+4 actor. No motor fit."""

from bridge import arm, M, TR, CameraDecision, observe, sealed, maze
import copy
from unittest.mock import patch
import torch
import exercise_time as A
from chronology import Publication
import contextlib

T = 64
F = 8
Q = 22


def load(fn):
    model, cfg, _, book, streams = A.build("cpu", 1, 320)
    src = torch.load(fn, weights_only=False, map_location="cpu", mmap=True)
    model.load_state_dict(src["model"])
    model.denoiser.place.fields.watching = False
    model.eval()
    book["store"].first_observation = 8
    return model, cfg, book, streams


@torch.no_grad()
def footage(m, cfg, st, raw, i):
    notes = []
    orig = TR.p1_losses

    def save(*a, **kw):
        return orig(*a, **kw, aside=notes)

    objects = []
    publish = Publication.save

    def before(self):
        objects.append(sealed(self.store))
        return publish(self)

    with patch.object(TR, "p1_losses", save), patch.object(Publication, "save", before):
        A.step(m, cfg, None, st, raw, i, update=False, noise=0.05, chronology=True)
    assert len(objects) == len(notes) == 1
    # Use the post-publication path as an intentionally unsafe comparison only.
    later = sealed(st["store"])
    later.t -= T
    old = objects[0]
    assert old.t == later.t
    return notes, old, later


def inspect(m, cfg, actor, clip, late=False, grad=False, what=None):
    notes, before, later = clip
    chosen = later if late else before
    seen = observe(m, cfg, notes, chosen)
    fields = m.denoiser.place.fields
    mode = contextlib.nullcontext() if grad else torch.no_grad()
    with mode:
        draw = torch.Generator().manual_seed(912)
        # Do not change a single row of the world for this observer.
        taken = actor.remember(fields, chosen, seen, draw=draw, entries=128)
        # Round-trip the real memory layout then use FP32 SDPA on the CPU.
        memories = tuple(t.float() for t in taken)
        h = actor.think(fields, seen, memories)
        last, carried = actor.decide(fields, seen, memories, h)
        assert last.shape == (1, T, 6) and last.isfinite().all()
        if grad:
            assert last.requires_grad
            # A seeded linear functional exercises Jacobians. No label, fit or optimizer.
            torch.manual_seed(55)
            (last * torch.randn_like(last)).sum().backward()
        return dict(
            early=h[0].detach(),
            action=last.detach(),
            prior=seen.before,
            belief=seen.after,
            look=seen.layers[0][0][:, :, :, M.N : M.N + M.G].float(),
            key=memories[0].detach(),
            value=memories[1].detach(),
            position=maze.SP.eye(seen.pos),
            sampled=int(actor.samples),
        ), (seen, memories, carried)


def show(x):
    return {k: v if isinstance(v, int) else [list(v.shape), float(v.abs().max())] for k, v in x.items()}


def test(path, probe=False, evaluate=None):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    m, cfg, st, streams = load(path)
    torch.manual_seed(482)
    actor = CameraDecision(cfg, m.denoiser.place.fields).eval()
    with torch.no_grad():
        torch.nn.init.normal_(actor.out.weight, std=0.04)
        # The last command head and desired contents normally start at zero.
        for ask in actor.asks.values():
            torch.nn.init.normal_(ask.question.wish.weight, std=0.006)
    print("model ready", flush=True)
    with A.slow(), arm.S.routed(True, False):
        a = streams.next(T)
        b = streams.next(T)
        with torch.no_grad():
            A.step(m, cfg, None, st, a, 0, update=False, noise=0.05, chronology=True)
        print("first window", flush=True)
        base = footage(m, cfg, copy.deepcopy(st), b, 1)
        print("second window", flush=True)
        result, info = inspect(m, cfg, actor, base)
        print("test", show(result), flush=True)
        if probe:
            return
        if evaluate is None:
            raise RuntimeError("Run interventions.py for a measured check")
        evaluate(m, cfg, actor, st, b, base, result, info, path)


if __name__ == "__main__":
    test(arm.W / "run/pilot.pt", probe=True)

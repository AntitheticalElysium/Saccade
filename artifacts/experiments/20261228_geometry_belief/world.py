"""Single-walk proof. The full three reads and actual carried state, the original archive and denoiser.
No scripted actions beyond the recorded walk. No AP1.6 files are altered.
"""

from pathlib import Path
import torch, numpy as np
import time, json, sys, os, copy, inspect, types, resource
from unittest.mock import patch
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import native as N
from native import M, TR, SP, D, OUT, network, processor
import carrier as C, confidence as L, confidence_eval as CE, walk_data as W
from retina import optics
import importlib.util

spec = importlib.util.spec_from_file_location(
    "maze_cpu_judge", N.HERE.parent / "20261225_grown_together" / "judge.py"
)
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)

J.DEV = torch.device("cpu")
assert Path(J.__file__).parent.name == "20261225_grown_together" and J.M is M
HOME = Path(__file__).parent.resolve()
HERE = OUT / "world"
HERE.mkdir(exist_ok=True)
TAPE = 120


@torch.no_grad()
def label(net, cfg):
    eps = [D.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}") for g in [0, 1] for j in range(24)]
    assert all(D.episode_fields(e)["split"] == "monitor" for e in eps)
    reader = J.Reader(net, cfg, eps)
    torch.save(
        dict(model=reader.net.state_dict(), fit=reader.error, source=N.sha(Path(J.__file__))),
        HERE / "reader.pt",
    )
    print("monitor-only color read", reader.error, flush=True)


def rgb():
    from torch import nn

    m = torch.load(HERE / "reader.pt", map_location="cpu", weights_only=True)
    assert m["source"] == N.sha(Path(J.__file__))
    r = object.__new__(J.Reader)
    r.net = nn.Sequential(
        nn.Linear(m["model"]["0.weight"].size(1), 256),
        nn.GELU(),
        nn.Linear(256, 256),
        nn.GELU(),
        nn.Linear(256, 27),
    )
    r.net.load_state_dict(m["model"])
    r.net.eval()
    return r


def schedule(g, j, condition, length):
    # Select solely by the damaged path. On DEV reuse the identical sensor statistics from the preceding assay.
    source = W.E.sensor(g)
    if g in W.E.DEV:
        d = CE.supplied(g, condition)
        single = {k: (v[:, j : j + 1] if k in W.SIGNALS else v[j : j + 1]) for k, v in d.items()}
    else:
        assert g in W.E.FIT
        pose = W.perceived(source["pose"], g, condition)[j : j + 1]
        s = W.choose(pose, W.reach())
        q = {k: z[j : j + 1] for k, z in source.items()}
        pred, features = W.all_features(q, g, pose, s, "correct")
        single = dict(
            pose=pose,
            cue=W.keys(g)[j : j + 1].numpy(),
            correct=pred,
            correct_fields=features.numpy().astype("float16"),
            s=s,
        )
    return single, source["correct"][j : j + 1, :length]


@torch.no_grad()
def collect(net, g, j, condition, length):
    d, depth = schedule(g, j, condition, length)
    pos = torch.from_numpy(d["pose"][:, :length]).float()
    step = torch.zeros_like(pos)
    step[:, 1:, :2] = optics.rot(pos[:, 1:, :2] - pos[:, :-1, :2], -pos[:, :-1, 2])
    step[:, 1:, 2] = pos[:, 1:, 2] - pos[:, :-1, 2]
    c = {k: z[:, :length].clone() for k, z in N.record(g, j).items()}
    c["position"] = optics.pack(pos, torch.from_numpy(depth), step)
    c["felt"][..., :3] = step
    parts = []
    inputs = []
    reads = []
    state = net.record.zero(1, "cpu")
    for a in range(0, length, 64):
        x = slice(a, a + 64)
        q = net.perception(c["frames"][:, x], c["fixation"][:, x])
        pre, post = net.record.scan(q.p, c["first"][:, x], state)
        state = post[:, -1].clone()
        parts.append(q.parts())
        inputs.append(net.belief.percept_embed(q, post))
        reads.append(pre)
    vis = M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"])
    return d, c, vis, torch.cat(reads, 1), torch.cat(inputs, 1)


class Shift:
    """Belief before t determines how camera s is interpreted, including at the cell-candidate stage."""

    def __init__(self, mode, data, span):
        self.mode = mode
        self.blank = J.P
        self.at = 0
        self.moves = 0
        self.steps = span
        self.xyz = torch.zeros(span + J.P, span + J.P, 3)
        if mode in L.SCHEMES:
            self.m, _ = L.restore(mode, TAPE)
            self.keys, self.ids, self.signal, self.a, self.b = CE.params(
                self.m, data, "correct", 0, W.TIMES[::8]
            )
            self.P = W.variant(("delta", TAPE))
            self.uv = self.P.basis()
            self.gain = self.m.head.softmax(0).view(1, 4, 1, 1)

    def recurrent(self, original, x, state, seq_idx=None, backend=None):
        assert x.ndim == 3 and len(x) == 1 and x.shape[1] % 2 == 0
        assert seq_idx is None or int(seq_idx.min()) == int(seq_idx.max())
        out = []
        for u in range(0, x.size(1), 2):
            t = self.at
            if self.mode in L.SCHEMES:
                uv = self.uv
                at = self.P.population(state.ssm, uv)
                change = (at * self.gain).sum(1) * 0.5
                # Strictly before percept t, includes no part of that comparison.
                if t > 0:
                    self.xyz[t + self.blank, self.blank : t + self.blank, :2] = (
                        self.keys[0, :t] @ change[0].mT
                    )
                if t >= 129 and (t - 129) % 8 == 0:
                    n = (t - 129) // 8
                    oldkey = self.keys[0, self.ids[0, n]]
                    v = self.a[0, n, :, None] * self.signal[0, n] / 0.5 - self.b[0, n, :, None] * (
                        oldkey @ at.mT
                    )
                    add = (uv[0] @ v.mT) @ (oldkey @ uv[1].mT)
                    state = C.change(state, state.ssm + add)
                    self.moves += 1
            y, state = original(x[:, u : u + 2], state)
            out.append(y)
            self.at += 1
        return torch.cat(out, 1), state

    def corrected(self, store, lane, row, pos, world, life, stop):
        assert lane.min() == lane.max() == 0 and (row < self.at + self.blank).all()
        return self.route(store, lane, row, pos, world, life, stop)

    def route_code(self):
        # The source, its eligibility rules and the relative viewing terms stay the same.
        # Substitute only temporary translated coordinates, not the immutable archive.
        from variants import replacement

        ref = M.PlaceStore.candidates
        left = "            u, w = SP.project(v[z][i][:, None], x[..., :3])"
        right = (
            """            delta = scratch[row[z][i],r]
            x = torch.cat([x[...,:3]+delta[:,None], x[...,3:]],-1)
"""
            + left
        )
        self.route = replacement(
            ref,
            [(left, right), ("self.eye[lane[z][i], r])", "(self.eye[lane[z][i], r] + delta[a]))")],
            scratch=self.xyz,
        )

    @contextmanager
    def install(self, net):
        mixer = net.belief.mixers[-1]
        base = mixer.forward
        self.route_code()

        def candidates(st, *args):
            return self.corrected(st, *args)

        def advance(*args, **opts):
            return self.recurrent(base, *args, **opts)

        with patch.object(M.PlaceStore, "candidates", candidates), patch.object(mixer, "forward", advance):
            yield


def panel_pairs(g, j):
    with np.load(J.PANEL) as q:
        i = np.where((q["mazes"] == [g, j]).all(1))[0].item()
        block = np.flatnonzero(q["cell_maze"] == i).reshape(-1, 81)
        kinds = q["cell_label"][block]
        t = q["cell_t"][block[:, 0]]
        best = np.sort(np.argsort(-(kinds == 4).sum(1), kind="stable")[:8])
        return t[best], kinds[best]


def resident():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def score(net, cfg, reader, w, st, times):
    frames = []
    for moment in times:
        i = int(moment)
        true = w["P"].p[0, i].float()
        light = w["P"].v[0, i].float()
        rgb = J.coarse(w["c"]["frames"][0, i])
        y = J.draw(net, cfg, w, st, i, False)[0]
        err = (y - true).square().mean(-1)
        true_rgb = (reader(true, light) - rgb).square().mean(-1)
        predicted = (reader(y, light) - rgb).square().mean(-1)
        frames.append(
            torch.stack([err.mean(0), err[0], predicted.mean(0), predicted[0], true_rgb], -1).numpy()
        )
    return np.stack(frames)


@torch.no_grad()
def evaluate(net, cfg, reader, dataset, mode, times, smoke=False):
    d, c, vis, record, embed = dataset
    L = embed.size(1)
    change = Shift(mode, d, L)
    tic = time.monotonic()
    with change.install(net) if mode != "stock" else nullcontext():
        pre, after, st = TR.live(net, cfg, c, vis, embed, record, torch.Generator().manual_seed(1))
        if mode != "stock":
            assert change.at == L
        p = cfg["data"]["context_prefix"]
        y = SP.point(c["position"])[:, :, st.slots]
        here = SP.eye(c["position"])
        assert torch.equal(st.point[:, p : p + L], y) and torch.equal(st.eye[:, p : p + L], here)
        w = dict(c=c, P=vis, record=record, before=pre, after=after)
        guess = net.outcome.features(pre, None)
        rew = -net.outcome.reward_logp(guess, c["reward"])[0, 1:]
        ext = -net.outcome.reward_logp(net.outcome.features(pre, embed), c["reward"])[0, 1:]
        print(mode, "history", L, round(time.monotonic() - tic, 2), resident(), flush=True)
        t1 = time.monotonic()
        scores = score(net, cfg, reader, w, st, times)
        assert torch.equal(st.point[:, p : p + L], y) and torch.equal(st.eye[:, p : p + L], here)
        assert np.isfinite(scores).all() and rew.isfinite().all() and ext.isfinite().all()
        print(mode, "score", len(times), round(time.monotonic() - t1, 2), resident(), flush=True)
        result = dict(
            scores=scores,
            prior=rew.numpy(),
            react=ext.numpy(),
            dt=time.monotonic() - tic,
            uses=change.moves,
            mb=resident(),
        )
        if smoke:
            result.update(
                field=change.xyz.numpy(),
                belief=pre.numpy(),
                notes=st.value.numpy(),
                views=st.point.numpy(),
                truth=c["frames"].numpy(),
            )
        return result


def proof(net, cfg, reader):
    # A real prefix with an old and a recent source and at least one update. No result selected by outcome.
    g, j, L = 10, 0, 206
    data = collect(net, g, j, "poor", L)
    times = [166, 197]
    ref = evaluate(net, cfg, reader, data, "stock", times, True)
    count = evaluate(net, cfg, reader, data, "bare", times, True)
    assert (ref["views"] == count["views"]).all()
    n = float(np.linalg.norm(ref["belief"] - count["belief"]) / np.linalg.norm(ref["belief"]))
    score = float(abs(ref["scores"] - count["scores"]).max())
    assert n < 0.0001 and score < 0.0002, (n, score)
    primary = evaluate(net, cfg, reader, data, "time", times, True)
    d, c, vis, record, emb = data
    # Edit cues and the evidence after the last tested observation, undoing no old change.
    later = copy.deepcopy(d)
    later["correct"][:, :, W.TIMES >= 197] *= -1
    later["correct_fields"][:, W.TIMES >= 197] *= -1
    perturbed = evaluate(net, cfg, reader, (later, c, vis, record, emb), "time", times, True)
    effect = float(abs(primary["scores"] - count["scores"]).max())
    gap = float(abs(primary["scores"] - perturbed["scores"]).max())
    prior = float(abs(primary["field"][: 197 + 9] - perturbed["field"][: 197 + 9]).max())
    later_response = float(abs(primary["field"] - perturbed["field"]).max())
    assert gap < 1.0e-6 and prior < 0.00001 and later_response > 0.00001
    assert effect > 0.000001
    assert np.array_equal(primary["views"], count["views"])
    details = dict(
        unchanged_address=True,
        neutral_belief=n,
        neutral_scores=score,
        probe_changes_output=effect,
        future_scores=gap,
        identical_prior=prior,
        future_does_change=later_response,
        peak_MiB=resident(),
    )
    print(details, flush=True)
    (HOME / "world_check.json").write_text(json.dumps(details, indent=1) + "\n")


if __name__ == "__main__":
    model, cfg, detail = network(2)
    if sys.argv[1] == "colors":
        label(model, cfg)
        sys.exit(0)
    probe = rgb()
    if sys.argv[1] == "proof":
        proof(model, cfg, probe)
    else:
        g, j, length = map(int, sys.argv[1:])
        data = collect(model, g, j, "poor", length)
        evaluate(model, cfg, probe, data, "time", np.linspace(length - 76, length - 1, 8).astype(int))

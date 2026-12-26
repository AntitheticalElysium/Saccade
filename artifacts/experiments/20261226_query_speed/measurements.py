"""Price the monitoring path itself. No removal of drawings, eyes, or diagnostics."""

from collections import defaultdict
from unittest.mock import patch
import json, inspect, time, os, copy
import torch
from base import M, D, TR, BASE, DIR, MAZE
from variants import install, replacement


def batch(place, st, Pe, b_pred, rin, c, lives, at, picks, ep_of, off, levels, sc, m, P, dev, model):
    groups = defaultdict(list)
    for i in lives:
        for t in picks[ep_of == i] - off[i] + 1:
            end = int(at[lives.index(i)]) + int(t)
            start = max(0, end - P)
            groups[end - start + 1].append((sum(map(len, groups.values())), start, int(i), int(t)))
    y = [None] * sum(map(len, groups.values()))
    k = len(levels)
    width = int(os.getenv("QS_WINDOWS", "8"))
    for n, all_ in groups.items():
        for a in range(0, len(all_), width):
            cases = all_[a : a + width]
            b = len(cases)
            idx = torch.tensor([p[1] for p in cases])[:, None] + torch.arange(n)[None]
            atgpu = idx.to(dev)

            def duplicate(t):
                return t[:, None].expand(b, k, *t.shape[1:]).flatten(0, 1)

            def rep(q):
                return duplicate(q[0, atgpu])

            x0 = tuple(rep(z) for z in Pe.parts())
            seeds = [
                torch.Generator(device=dev).manual_seed(m["fixed_noise_seed"] * 1_000_003 + i * 4099 + t) for _, _, i, t in cases
            ]
            noise = tuple(torch.cat([torch.randn(z[:k].shape, device=dev, generator=g) for g in seeds], 0) for z in x0)
            sg = torch.full((b * k, n), sc["context_signal"], device=dev, dtype=torch.long)
            sg[:, -1] = levels.repeat(b)
            val = sg, torch.full_like(sg, k.bit_length() - 1)
            # Search each physical history once. Eight noise draws re-use the addresses,
            # while their actual queries and answers remain independent.
            row = atgpu + P
            run = M.PlaceRun(
                place, st, torch.zeros_like(row), row, *(c[name][0, atgpu] for name in ("position", "world", "episode")), st.t
            )
            src, where, spans, pair = run.index
            run.index = (src, duplicate(where.view(b, n)).flatten(), duplicate(spans.reshape(b, n, -1, 2)).reshape(-1, 2), pair)
            memory = model.belief.memory(rep(b_pred)), duplicate(rin[0, idx].to(dev))
            losses = M.shortcut_loss(
                model.denoiser,
                x0,
                rep(c["prev_action"]),
                memory,
                rep(c["fixation"]),
                rep(c["episode"]),
                rep(c["valid"]),
                rep(c["position"]),
                sc,
                torch.zeros(b * k, dtype=torch.bool, device=dev),
                False,
                [val] * 2,
                noise,
                run,
            )
            for meta, z in zip(cases, losses[:, -1].reshape(b, k).float().cpu()):
                y[meta[0]] = z
    assert all(z is not None for z in y)
    return y


def install_batch():
    src = inspect.getsource(TR._read)
    a = src.index("            for i, t in ((i, int(t))")
    b = src.index("    G1 = torch.stack(losses)", a)
    return replacement(
        TR._read,
        [
            (
                src[a:b],
                """            losses.extend(batch(place,st,Pe,b_pred,rin,c,lives,at,picks,ep_of,off,levels,sc,m,P,dev,model))
""",
            )
        ],
        batch=batch,
    )


def reference_rekeys(old):
    @torch.no_grad()
    def rekey(self, f, stop, piece=512):
        # During the fixed monitor only, the encoder, normalization statistics and projections are constant.
        if not hasattr(self, "_unchanged") or self.key is None or self.t <= self._unchanged or f.watching:
            old(self, f, stop, piece)
        else:
            s = slice(self._unchanged, stop)
            self.key[:, s] = f.thing(self.look[:, s], self.sharp[:, s], self.at[:, s].long()).to(self.key.dtype)
            self.kin[:, s] = f.moment(*self.split(f, s)).to(self.kin.dtype)
        self._unchanged = stop

    return rekey


def release(m, cfg, split, state, prev, small, steps):
    from saccade.predictive_eye import Controller, qualify
    import tempfile

    # Fresh rollout buffers in each case. The gating tapes themselves are unchanged.
    with tempfile.TemporaryDirectory(dir=DIR / "run") as out:
        cfg = copy.deepcopy(cfg)
        if steps:
            cfg["fixation"]["predictive_eye"]["release"]["draws"] = 2
        single = split["monitor"] if MAZE else [e for e in split["monitor"] if not e.world]
        with torch.no_grad():
            eye = Controller(m, cfg, out, torch.device("cuda"), 1)
            s = {
                **state,
                "trace_rows": 0,
                "log_bytes": 0,
                "published": prev["published"],
                "served_version": prev["served_version"],
            }
            eye.load_state(s)
        train = split["train"]
        cap = (
            max(sum(train[i].T + 1 for i in g) for g in D.worlds(train))
            + cfg["data"]["context_prefix"]
            + max(cfg["data"]["chunk_steps"])
        )
        m.belief.recollection.room = 1 if small else cap
        return qualify(m, eye, single)


def main():
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=["monitor", "release"])
    a.add_argument("--limited", type=int, default=0)
    a.add_argument("--modes", nargs="+", default=["base", "batch"])
    a.add_argument("--out", required=True)
    g = a.parse_args()
    TR.pin_kernels()
    torch.manual_seed(1)
    ck = torch.load(BASE / "ckpt_02.pt", weights_only=False, mmap=True, map_location="cpu")
    cfg = ck["cfg"]
    m = M.M0(cfg).cuda()
    m.load_state_dict(ck["model"])
    split = D.load_split(cfg)
    one = torch.load(BASE / "ckpt_01.pt", weights_only=False, mmap=True, map_location="cpu")
    epochs = split["monitor"]
    if g.limited:
        by = {}
        for e in epochs:
            by.setdefault((e.store, e.world or id(e)), []).append(e)
        cnt = defaultdict(int)
        epochs = []
        for (s, _), entries in by.items():
            if cnt[s] < g.limited:
                epochs.extend(entries)
            cnt[s] += 1
    out = []
    import contextlib

    for tag in g.modes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        active = set(tag.split("+"))
        method = "+".join(sorted(active - {"batch", "reuse_history", "tiny"}))
        with install(method), contextlib.ExitStack() as scope:
            if "batch" in active:
                scope.enter_context(patch.object(TR, "_read", install_batch()))
            if "reuse_history" in active:
                scope.enter_context(patch.object(M.PlaceStore, "rekey", reference_rekeys(M.PlaceStore.rekey)))
            torch.cuda.synchronize()
            begin = time.monotonic()
            if g.kind == "monitor":
                size = min(g.limited * 20, 100) if g.limited else None
                ret = TR.monitor(m, cfg, epochs, size)
            else:
                ret = release(m, cfg, split, ck["fixation_controller"], one["fixation_controller"], "tiny" in active, g.limited)
            torch.cuda.synchronize()
            cost = time.monotonic() - begin
            print(tag, g.kind, cost, str(ret)[:90])
            out.append(
                dict(mode=tag, limited=g.limited, seconds=cost, peak=torch.cuda.max_memory_allocated() / 2**30, result=ret)
            )
            (DIR / (g.out + ".json")).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

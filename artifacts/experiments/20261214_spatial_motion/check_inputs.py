"""CPU audit of the paired panels, engine replay joins, camera projection and held-out episode boundaries."""

import json
from types import SimpleNamespace
import numpy as np
import torch
from saccade import train as T, data as D, model as M
from .common import OUT, OLD, BANK, origin, load, dump
from .world import prev, live, apply_rotations
from .dreams import engine_fork
from .screen import attention, capture


@torch.no_grad()
def main():
    cfg = T.load_cfg()
    torch.set_num_threads(2)
    torch.manual_seed(7102)
    den = M.M0(cfg).denoiser.eval()
    den.load_state_dict(
        {k[9:]: v for k, v in load(origin(73034) / "world.pt").items() if k.startswith("denoiser.")}
    )
    apply_rotations(den)
    n = 4
    cache = den.new_cache()
    pose = torch.zeros(n, 1, 2, dtype=torch.int64)
    x = tuple(torch.randn(n, 1, *s) for s in ((81, 16), (9, 64), (8,)))
    mem = torch.randn(n, 1, den.K, 256), torch.randn(n, 1, 81, M.Record.size(cfg))
    cmd = torch.ones(n, 1, dtype=torch.long)
    fix = torch.randint(1, 8, (n, 1, 2))
    from .spatial import with_position

    _, kv = den.step(x, cmd, cmd, mem, fix, cache, place=with_position(None, pose))
    cache = den.commit(cache, kv)
    with capture(den) as qs:
        a = den.step(x, cmd, cmd, mem, fix, cache, place=with_position(None, pose))[0][0]
    with capture(den) as qs2:
        b = den.step(x, cmd, cmd, mem, fix, cache, place=with_position(None, pose + 1))[0][0]
    assert not torch.equal(a, b)
    assert not torch.equal(qs[0], qs2[0])
    state = SimpleNamespace(cache=cache)
    probs = attention(qs, state, torch.tensor([[[1, 0]]] * n))
    assert probs.shape[0] == n and probs.isfinite().all()
    panels = json.load(open(BANK / "panels.json"))["panels"]
    split = D.load_split(cfg)
    seen = set()
    out = {}
    for panel in ("ordinary", "load", "replicate"):
        spec = panels[panel]
        items = spec["items"][:32] if panel == "ordinary" else spec["items"]
        items = sorted(items, key=lambda a: a["length"])
        eps = {e.key: e for e in split[spec["split"]]}
        absolute, tiles, offset = prev.P.raw_labels(spec["split"])
        accepted = 0
        valid_steps = 0
        warms = []
        for left in range(0, len(items), 4):
            rows = items[left : left + 4]
            games = [eps[q["key"]] for q in rows]
            keys = [e.key for e in games]
            assert not seen.intersection(keys)
            seen.update(keys)
            warm = 128 if panel == "ordinary" else min(r["length"] for r in rows) - 32
            warms.append(warm)
            c = live.gather(
                SimpleNamespace(cfg=cfg, device=torch.device("cpu")),
                games,
                [0] * 4,
                warm + 32,
                prev.seedof(panel, left, "fix"),
            )
            roots = np.array([offset[e.shard, e.slot] for e in games])
            initial = absolute[roots].astype(int)
            assert np.array_equal(
                c["position"][:, warm - 1 :].numpy() + initial[:, None],
                absolute[roots[:, None] + np.arange(warm - 1, warm + 32)],
            )
            assert c["valid"].all() and not c["first"][:, 1:].any()
            assert torch.equal(c["action"][:, :-1], c["prev_action"][:, 1:])
            if panel != "ordinary":
                _, ref = engine_fork(c, panel, keys, warm, initial)
                accepted += int(ref["verified"].sum())
                valid_steps += int(ref["alive"][ref["verified"]].sum())
                assert ref["view"].shape == (4, 32, 63)
        out[panel] = dict(
            episodes=len(items), prefix_lengths=warms, engine_valid=accepted, engine_steps=valid_steps
        )
    keys = set(q["ep"] for q in json.load(open(OLD / "screen_roots.json")))
    assert len(keys) == 48 and len(seen) == 64 and not seen.intersection(keys)
    out["overlap_with_screen"] = len(seen.intersection(keys))
    out["train_overlap"] = len(seen.intersection(e.key for e in split["train"]))
    out["projection_shape"] = list(probs.shape)
    dump(OUT / "panel_check.json", out)
    print(out)


if __name__ == "__main__":
    main()

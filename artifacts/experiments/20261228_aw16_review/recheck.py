"""Noise-on identical-goal control on 851059ba. Private, read-only CPU replay.
Do the scorer's *two instances of the same question* receive the same answer?"""

import sys, torch, json, hashlib, time, copy, inspect
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HOME = Path(__file__).parent.resolve()
import switch as S
from aw16 import D, TR, MO
import examine as X
from lessons import Lessons, facts

assert X.HERE == S.A and not torch.cuda.is_available()


@torch.no_grad()
def replay(parts, ep, with_state):
    model, cfg, actor, _ = parts
    seed = 1
    prefix = cfg["data"]["context_prefix"]
    s = Lessons([ep], 1, prefix, seed, None, cfg["data"]["corpora"])
    g = ep.key
    t = 82
    f = D.episode_fields(ep)
    for w, u in s.cur:
        s.visits[u] = w, s.known(w)["goal"].astype(np.int64), np.r_[np.float32(0), f["rewards"].numpy()]
    dice = torch.Generator("cpu").manual_seed(1)
    rows = json.loads(X.PANEL.read_text())[g][str(t)]
    left, right = rows[0][:2]
    original = TR.p1_losses
    block_state = [None]

    def branches(c, at):
        block_state[0] = torch.get_rng_state()
        if at <= t < at + c["ts"].shape[1] - prefix:
            for name, goal in (("first", left), ("same", left), ("next", right)):
                z = {**c, "felt": c["felt"].copy()}
                z["felt"][0, t - at + prefix, -3:] = facts()[g]["colours"][goal].numpy()
                yield z, name

    def real(*v, **kw):
        if with_state:
            torch.set_rng_state(block_state[0])
        return original(*v, **kw)

    past = {}
    data = {}
    torch.manual_seed(18652)
    with patch.object(TR, "p1_losses", real):
        for c, seen, st, key in X.lived(model, cfg, s, t + 1, dice, branches):
            pred = X.answers(
                actor, model.denoiser.place.fields, st, seen, past if key is None else dict(past), dice, cfg
            )
            if key is None:
                continue
            data[key] = dict(
                quality=st.quality.clone(),
                filed=st.value.clone(),
                tokens=seen.layers[-1][0].clone(),
                history=seen.before.clone(),
                command=torch.tensor(pred[0, -1]),
                all=torch.tensor(pred),
                draws=torch.cat([r.flatten().long() for r in actor.drawn]),
                frame=torch.tensor(c["fixation"]),
            )
            print(key, pred[0, -1], flush=True)

    def diff(alt):
        out = {}
        for k, v in data["first"].items():
            x = data[alt][k]
            delta = x.float() - v.float()
            out[k] = dict(
                equal=torch.equal(x, v),
                peak=float(delta.abs().max()),
                relative=float(delta.norm() / v.float().norm().clamp_min(1e-9)),
            )
        return out

    return dict(duplicate=diff("same"), color=diff("next"))


if __name__ == "__main__":
    started = time.monotonic()
    source = hashlib.sha256(Path(X.__file__).read_bytes()).hexdigest()
    parts = S.create(SimpleNamespace(device="cpu", smoke=True, checkpoint=None))
    cfg = parts[1]
    ep = D.Episode("artifacts/maze_v2", 2, 23, 1000, "maze-v2:2:23")
    scores = {}
    for name, sync in [("staged", False), ("match_world_rng", True)]:
        q = replay(parts, ep, sync)
        scores[name] = q
        print(
            name,
            q["duplicate"]["command"],
            q["color"]["command"],
            round(time.monotonic() - started, 1),
            flush=True,
        )
    assert scores["match_world_rng"]["duplicate"]["command"]["equal"]
    assert scores["match_world_rng"]["color"]["command"]["peak"] > 1.0e-5
    out = dict(
        exam=source,
        source_unchanged=source == hashlib.sha256(Path(X.__file__).read_bytes()).hexdigest(),
        entries=cfg["motor"]["entries"],
        results=scores,
    )
    (HOME / "noise.json").write_text(json.dumps(out, indent=1) + "\n")

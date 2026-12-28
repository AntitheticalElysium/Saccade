"""Read-only frozen AP1.6. CPU recurrence, exact schedule of the moment reads.
Only the judge uses true global coordinates. No denoiser or action-policy fitting."""

from pathlib import Path
import sys, os, time, hashlib, json, gc
import numpy as np
import torch
from unittest.mock import patch
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "run"
A = HERE.parent / "20261228_aw16_motor"
P = HERE.parent / "20261227_ap16_mazes"
sys.path.insert(0, str(A))
import aw16 as B
from aw16 import TR, D, M, SP
import processor

assert Path(processor.__file__).parent == A and Path(M.__file__).parent == P / "arm/maze/saccade"
assert not torch.cuda.is_available()
torch.set_num_threads(1)
RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
STEPS = 1001
PICK = np.arange(7, 1000, 8)
GROUPS = dict(train=list(range(10, 20)), early=[20], dev=[2, 3, 4, 5])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def network(k):
    path = ROOT / "artifacts" / "saccade_ap16_maze" / "p1_world1" / f"ckpt_{k:02d}.pt"
    ck = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
    assert ck["state"]["frames"] == k * 2560000 and ck["evaluation_only"] and "motor" not in ck
    cfg = ck["cfg"]
    assert cfg["data"]["channels"] == 4 and cfg["data"]["monitor_fraction"] == 0
    assert cfg["memory"]["asking"]["mamba"]["layers"] == [3, 4, 5]
    assert cfg == B.mark(B.configuration())
    source = ck["provenance"]
    for f in ["model.py", "data.py", "train.py", "m0.yaml", "asking.py", "space.py"]:
        place = Path(M.__file__).parent / f
        assert source["source_sha256"][str(place.relative_to(ROOT))] == sha(place)
    assert sha(ROOT / "artifacts/maze_v2/manifest.json") == source["manifest_sha256"]["artifacts/maze_v2"]
    torch.manual_seed(1)
    model = M.M0(cfg)
    model.load_state_dict(ck["model"])
    model.requires_grad_(False).eval()
    model.denoiser.place.fields.watching = False
    details = dict(
        checkpoint=str(path.relative_to(ROOT)),
        model=sha(path),
        frames=ck["state"]["frames"],
        tape="fixed uniform 831,g,j",
        layers=model.belief.recollection.layers,
        eye_in_checkpoint=ck["fixation_controller"]["served_version"],
        input=cfg["data"]["corpora"],
        cpu=sha(Path(processor.__file__)),
        formula=sha(Path(sys.modules["cpu"].__file__)),
        sources={
            k: v
            for k, v in source["source_sha256"].items()
            if k.endswith(("train.py", "model.py", "data.py", "asking.py", "space.py"))
        },
        state=ck["state"],
        fields=model.denoiser.place.fields.on.tolist(),
    )
    return model, cfg, details


def episode(g, j):
    assert g in sum(GROUPS.values(), []) and 0 <= j < 24
    return D.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")


def record(g, j):
    ep = episode(g, j)
    raw = D.episode_fields(ep)
    assert raw["episode_id"] == ep.key and raw["split"] == ("dev" if g < 6 else "train")
    fix = D.fixation_prior(np.random.default_rng([831, g, j]), (STEPS,))
    lines = [(0, 1, t, int(u), int(v)) for t, (u, v) in enumerate(fix)]
    return TR.tensors(D.gather([ep], [lines], None), "cpu")


def project(net, c):
    # Exact full-record pass and a matched reset every 8 frames.
    bank, inp, now, local = [], [], [], []
    h = net.record.zero(1, "cpu")
    for start in range(0, STEPS, 64):
        block = slice(start, start + 64)
        at = c["first"][:, block]
        vis = net.perception(c["frames"][:, block], c["fixation"][:, block])
        _, hold = net.record.scan(vis.p, at, h)
        h = hold[:, -1].clone()
        inp.append(net.belief.percept_embed(vis, hold))
        z = net.belief.percept_embed(vis, torch.zeros_like(hold))
        now.append(z)
        fresh = at.clone()
        fresh[:, ::8] = True
        _, cut = net.record.scan(vis.p, fresh, net.record.zero(1, "cpu"))
        local.append(net.belief.percept_embed(vis, cut))
        bank.append(vis.parts())
    return M.Percept(*(torch.cat(v, 1) for v in zip(*bank)), c["fixation"]), *[
        torch.cat(z, 1) for z in (inp, now, local)
    ]


def pack(net, c, emb):
    return net.belief.tokens(emb, *(c[k] for k in ("reward", "terminated", "action", "felt")))


def recall(net, cfg, c, v, emb, info=False):
    mind = net.belief
    hidden = {}

    def inspect(mod, args):
        if args[-1] == 0:
            hidden.setdefault("lower", []).append(args[0][:, ::2])

    hook = mind.recollection.register_forward_pre_hook(inspect)
    try:
        pred, corrected, store = TR.live(net, cfg, c, v, emb, None, gen=None)
    finally:
        hook.remove()
    return dict(belief=corrected, pred=pred, lower=torch.cat(hidden["lower"], 1)), store


def replay(net, c, emb, reset=False):
    b = net.belief
    tokens = pack(net, c, emb)
    first = c["first"].clone()
    if reset:
        first[:, ::8] = True
    y, _ = b(tokens, b.initial(1, "cpu"), first.long().cumsum(1).repeat_interleave(2, 1), fresh=first)
    return y[:, ::2]


def confirm(net, cfg, c, v, emb, orig, store):
    # Replay using the finalized moment codes with the correct causal prefix at every refresh.
    # At time a the only just-settled fact comes from observation a.
    b = net.belief
    carry = b.initial(1, "cpu")
    src = pack(net, c, emb)
    out, alternate = [], []
    for a in range(0, STEPS, 64):
        now = 8 + a
        past = b.recollection.past(store, t=now)
        r = src[:, 2 * a : 2 * (a + 64)]
        fresh = c["first"][:, a : a + 64]
        y, carry = b(r, (*carry[:-1], past), fresh.long().cumsum(1).repeat_interleave(2, 1), fresh=fresh)
        out.append(y[:, ::2])
    gap = float((torch.cat(out, 1) - orig["belief"]).abs().max())
    assert gap < 5e-5
    # At fixed felt steps, damage only absolute and surface address. The moment-only
    # reader should be blind to that intervention. Confirm that storage really moved.
    c2 = {**c, "position": c["position"].clone()}
    c2["position"][:, :, :-3] = c2["position"][:, :, :-3].flip(1)
    candidate, changed = recall(net, cfg, c2, v, emb)
    pos = float((changed.eye - store.eye).abs().max())
    earlier = max(float((orig[k] - candidate[k]).abs().max()) for k in orig)
    assert pos > 1.0 and earlier == 0.0
    next_c = {**c, "action": c["action"].clone()}
    next_c["action"][:, 615:] = (next_c["action"][:, 615:] + 1) % 6
    edits, _ = recall(net, cfg, next_c, v, emb)
    before = float((edits["belief"][:, :616] - orig["belief"][:, :616]).abs().max())
    after = float((edits["belief"][:, 616:] - orig["belief"][:, 616:]).abs().max())
    assert before < 1.0e-5 and after > 1.0e-4
    return dict(
        replayed=gap, changed_map=pos, belief_shift=earlier, action_prefix=before, action_later=after
    )


@torch.no_grad()
def once(net, cfg, g, j, proof=False):
    c = record(g, j)
    q, e, now, mini = project(net, c)
    a, st = recall(net, cfg, c, q, e)
    zero = replay(net, c, e)
    local = replay(net, c, mini, True)
    case = confirm(net, cfg, c, q, e, a, st) if proof else {}
    out = {
        **a,
        "without": zero,
        "recent": local,
        "input": pack(net, c, e)[:, ::2],
        "one": pack(net, c, now)[:, ::2],
    }
    assert all(v.shape == (1, STEPS, 256) and v.isfinite().all() for v in out.values())
    # Codes for later independent, cue-controlled experiments, never including camera points.
    save = dict(
        emb=e[0].half().numpy(),
        motion=c["felt"][0, :, :3].numpy(),
        felt=c["felt"][0].numpy(),
        action=c["action"][0].numpy(),
        reward=c["reward"][0].numpy(),
        first=c["first"][0].numpy(),
        look=c["fixation"][0].numpy(),
    )
    save.update({k: v[0, PICK].float().numpy() for k, v in out.items()})
    case.update(recall_difference=float((zero - a["belief"]).norm() / a["belief"].norm()))
    return save, case


def run(k, what):
    net, cfg, details = network(k)
    base = OUT / f"native{k}"
    base.mkdir(exist_ok=True, parents=True)
    idfile = base / "identity.json"
    details["script"] = sha(Path(__file__))
    if idfile.exists():
        assert json.loads(idfile.read_text()) == details
    else:
        idfile.write_text(json.dumps(details))
    shards = sum(GROUPS.values(), []) if what == "all" else [10] if what == "smoke" else GROUPS[what]
    tic = time.monotonic()
    for g in shards:
        for j in range(2 if what == "smoke" else 24):
            dst = base / f"{g}-{j}.npz"
            if dst.exists():
                continue
            result, case = once(net, cfg, g, j, proof=(g == 10 and j < 2))
            with dst.with_suffix(".partial").open("wb") as ff:
                np.savez(ff, **result, summary=json.dumps(case))
            dst.with_suffix(".partial").replace(dst)
            if j < 2 or j % 4 == 3:
                print(g, j, round(time.monotonic() - tic, 2), case, flush=True)
        D.shard.cache_clear()
    print("done", what, round(time.monotonic() - tic, 2))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])

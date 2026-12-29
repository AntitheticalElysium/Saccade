"""Split the initial-key intervention in the motor. It changes more than stored addresses.
Use the pilot's own schedules for all inputs. Train no weights.
"""

import numpy as np, time, sys
from base import M, torch, BASE, DIR, TR, WORLD
from records import metadata, load, actions, save
from unittest.mock import patch
from contextlib import ExitStack
from functools import partial
import math
import torch.nn.functional as F


def answer(condition, round_id, piece, h, there, given, bulk, key, contents, asked=None):
    if condition == "only3" and round_id != 2 or condition == "drop3" and round_id == 2:
        return piece.back(h.new_zeros(*h.shape[:-1], piece.back.in_features))
    if condition == "calibrated":
        bulk = bulk + math.log(8192 / 5120)
    q = piece.pose(h, there, given, bulk).to(key.dtype)
    if condition == "winner":
        with torch.autocast("cuda", enabled=False):

            def hard(x, k, v):
                z = torch.bmm(x, k.mT, out_dtype=torch.float32)
                return v.gather(1, z.argmax(2)[..., None].expand(-1, -1, v.size(-1)))

            v = torch.cat([hard(x, k, u) for x, k, u in zip(q.split(16), key.split(16), contents.split(16))])
    else:
        v = F.scaled_dot_product_attention(q[:, None], key[:, None], contents[:, None], scale=1.0)[:, 0]
        if condition in ("per_pass", "per_token"):
            n = 4 if condition == "per_token" else q.size(1) // 2
            with torch.autocast("cuda", enabled=False):
                # The last factual component is one on each eligible observation and zero on null.
                view = v.float().unflatten(1, (-1, n))
                mass = view[..., 211:212]
                pooled = view.sum(2, keepdim=True) / mass.sum(2, keepdim=True).clamp_min(1e-15)
                v = (mass * pooled).to(v.dtype).flatten(1, 2)
    return piece.back(v.unflatten(1, (*h.shape[1:3], -1)).flatten(-2))


import anatomy as A, exam as E


def window(w, win, first):
    mo, f = w.motor, w.fields
    seen = win.seen
    own, _ = win.memories(w, win.lane, False)
    now = mo.present(f, seen)
    with A.key(f, first):
        old, _ = win.memories(w, win.lane, False)
        then = mo.present(f, seen)
    assert torch.equal(own[1], old[1]) and torch.equal(own[2], old[2])

    def decide(past=False, given=False, seed=False, empty=False):
        k, v, b = old if past else own
        if empty:
            k = k.clone()
            k[:, 1:, mo.D + 1] = -1e4

        def what(*args):
            return then[0] if given else now[0], then[1] if seed else now[1]

        with patch.object(mo, "remember", lambda *x, **kw: (k, v, b)), patch.object(mo, "present", what):
            return mo(f, win.store, seen, None)[0][0]

    def alter(k):
        with ExitStack() as scope:
            for i, r in enumerate(mo.asks.values()):
                scope.enter_context(patch.object(r, "forward", partial(answer, k, i, r)))
            return decide()

    assert torch.all(own[1][:, 1:, 211] == 1) and torch.all(own[1][:, 0, 211] == 0)
    return {
        "as is": decide(),
        "store": decide(past=True),
        "cue": decide(given=True),
        "state": decide(seed=True),
        "both_now": decide(given=True, seed=True),
        "all": decide(True, True, True),
        "none": decide(empty=True),
        "none_state": decide(seed=True, empty=True),
        **{k: alter(k) for k in ["winner", "per_token", "per_pass", "only3", "drop3", "calibrated"]},
    }


@torch.no_grad()
def main(few):
    m, cfg, w = E.load(BASE / "ckpt_02.pt")
    init = M.M0(cfg).denoiser.place.fields.view.state_dict()
    full = load(WORLD, 2, "how-motor")
    tape = full["rows"]
    labels = list(full["names"])
    start = time.monotonic()
    parts = []
    copies={}
    # Repeat the three archive controls directly using the original methods,
    # on the exact same in-memory state, without caching the old keys.
    def original(win,j):
        with ExitStack() as s:
            if j==5:s.enter_context(A.key(w.fields,init))
            if j==12:
                part=list(w.motor.asks.values())[2]
                hook=part.register_forward_hook(lambda m,x,y: m.back(y.new_zeros(*y.shape[:-1],m.back.in_features)).to(y.dtype))
                s.callback(hook.remove)
            return w.motor(w.fields,win.store,win.seen,None,draw=torch.Generator(E.DEV).manual_seed(win.a),
                  whose=torch.tensor([win.lane],device=E.DEV))[0][0]
    with TR.autocast(E.DEV, cfg):
        for i, world, life, store, lane, begin, best, need in E.walk(m, cfg, w, 48):
            for a in map(int, begin):
                win = E.Window(m, cfg, life, store, lane, a)
                y = window(w, win, init)
                names = list(y)
                pred = torch.stack(list(y.values()), 1).float().log_softmax(-1)[8:]
                t = np.arange(a + 8, a + 64)
                target = torch.as_tensor(best[t], device=pred.device).clamp(max=pred.size(-1) - 1)
                p = pred.gather(2, target[:, None, None].expand(-1, len(y), 1))[:, :, 0].cpu().numpy()
                cmd = pred.argmax(-1).cpu().numpy()
                r = tape[(tape[:, 0] == i) & (tape[:, 1] >= a + 8) & (tape[:, 1] < a + 64)]
                np.testing.assert_array_equal(r[:, 1], t)
                for col, old in [(0, "as it is"), (5, "first key"), (12, "without round 3")]:
                    j = labels.index(old)
                    check=original(win,col)
                    torch.testing.assert_close(check,list(y.values())[col],rtol=0,atol=0)
                    historical=r[:,4+len(labels)+j]
                    missed=cmd[:,col]!=historical
                    gaps=pred[:,col].topk(2,-1).values.diff(dim=-1).abs().flatten().cpu().numpy()
                    valid=r[:,3]<pred.size(-1)
                    err=np.abs(p[valid,col]-r[valid,4+j])
                    row=copies.setdefault(old,dict(count=0,changed=0,low_windows=[],max_label_error=0.,sum_label_error=0.,scored=0,max_switched_gap=0.))
                    row['count']+=len(missed);row['changed']+=int(missed.sum())
                    if valid.any():
                        row['max_label_error']=max(row['max_label_error'],float(err.max()))
                        row['sum_label_error']+=float(err.sum());row['scored']+=int(valid.sum())
                    if missed.any():row['max_switched_gap']=max(row['max_switched_gap'],float(gaps[missed].max()))
                    if missed.mean()>=.03:
                        row['low_windows'].append(dict(i=int(i),a=int(a),t=t[missed].tolist(),gaps=gaps[missed].tolist(),saved=historical[missed].tolist(),current=cmd[missed,col].tolist()))
                parts.append(np.column_stack([r[:, :4], p, cmd]))
                del win, y
            print(i, time.monotonic() - start, flush=True)
            if len(parts) >= 8 * few:
                break
    z = np.concatenate(parts)
    save("alignment_"+WORLD,copies)
    reports = actions(z, names, metadata(WORLD, z))
    extra = np.column_stack([z[:, :4], z[:, [10, 11, 10 + len(names), 11 + len(names)]]])
    reports["empty_only"] = actions(extra, ["empty", "empty_state"], metadata(WORLD, z))
    save("basis_" + WORLD, reports)
    np.savez_compressed(DIR / "run" / ("basis_" + WORLD + ".npz"), rows=z, arms=names)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 48)

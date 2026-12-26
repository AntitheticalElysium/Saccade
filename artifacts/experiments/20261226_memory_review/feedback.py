"""Direct pulse on access in the trained arm. A private CPU process, no file writes to a checkpoint or to source."""

from cpu_mamba import torch, TRAIN as tr, encode, D, np, load, note, NEW, E
from paired import dump
import inspect
from cpu_mamba import M, cpu

# Previous CPU reference evaluated (b + h_next) - h_next on the diagonal.
# Cancel the identical terms first so that future steps cannot affect rounding.
reference = inspect.getsource(cpu)
old = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
assert reference.count(old) == 1
env = dict(cpu.__globals__)
exec(reference.replace(old, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), env)
M.FunctionalMamba3.forward = env["cpu"]

assert NEW and E == 2


def observe(model, cfg, ev, switch=-1, held=None, extra=None):
    a = model.belief.recollection
    asked = []
    calls = []
    replies = []
    old = a.ask

    def tap(mod, args, out):
        asked.append(torch.cat([o.flatten(1).detach().clone() for o in out]))

    def intervene(x, k, v, born, now, no):
        lo = int(now[0]) - 8
        mask = no.clone()
        if lo <= switch < lo + x.shape[1]:
            mask[0, switch - lo] = True
        sent = old(x, k, v, born, now, mask)
        # The actual question includes all coordinates, weights, age, null score, not just its hidden input.
        calls.append(x.detach().clone())
        replies.append(sent.detach().clone())
        return sent

    def note_question(mod, args, out):
        asked.append(torch.cat([o.detach().flatten(2) for o in out], -1).clone())

    a.ask = intervene
    h = a.question.register_forward_hook(note_question)
    try:
        _, post, st = tr.live(
            model, cfg, ev["c"], ev["pe"], ev["e"] if extra is None else extra, None, gen=None, other=held
        )
    finally:
        del a.ask
        h.remove()
    return dict(
        inside=torch.cat(calls, 1)[0],
        question=torch.cat(asked, 1)[0],
        reply=torch.cat(replies, 1)[0],
        post=post[0],
    ), st


def compare(z, y, t):
    sel = dict(
        now=slice(t, t + 1),
        next=slice(t + 1, t + 2),
        until_block=slice(t + 1, (t // 64 + 1) * 64),
        future=slice((t // 64 + 1) * 64, None),
    )
    result = {}
    for k in z:
        d = (z[k] - y[k]).abs()
        if d[:t].any():
            note(
                "prior discrepancy",
                k,
                t,
                float(d[:t].max()),
                float(d[t].max()),
                float(d[t + 1 :].max()),
                int((d[:t].amax(-1) > 0).sum()),
            )
        assert not d[:t].any()
        r = result[k] = dict(maximum=float(d.max()), previous=float(d[:t].max()))
        for s, w in sel.items():
            r[s] = dict(
                maximum=float(d[w].max()), ratio=float((z[k][w] - y[k][w]).norm() / z[k][w].norm().clamp_min(1e-8))
            )
        changed = d.amax(-1) > 0
        r["first"] = int(changed.nonzero()[0]) if changed.any() else None
    return result


@torch.no_grad()
def main():
    model, cfg = load()
    result = {"edits": []}
    noise = []
    for i in [0, 1, 48, 72, 108, 143]:
        ev = encode(model, cfg, i)
        v, st = observe(model, cfg, ev)
        # Broken sensor: seeds by final metadata, the same for every maze on a one-world run.
        z, _ = st.split(model.denoiser.place.fields, slice(8, st.t))
        noise.append(z["broken"][0].float().cpu().numpy())
        idem, _ = observe(model, cfg, ev, held=st)
        assert all(torch.equal(idem[n], v[n]) for n in v)
        for at in [900, 1800]:
            t = next(t for t in range(at, at + 64) if t % 64 <= 61 and not ev["c"]["first"][0, t : t + 3].any())
            for kind, record in [("fixed", st), ("responsive", None)]:
                y, next_ = observe(model, cfg, ev, t, held=record)
                a = compare(v, y, t)
                a.update(
                    i=i,
                    t=t,
                    condition=kind,
                    store_changed=float((st.codes.float() - next_.codes.float()).abs().max()),
                )
                note(
                    "path",
                    i,
                    t,
                    kind,
                    [(k, a[k]["first"], a[k]["previous"]) for k in ("inside", "question", "reply", "post")],
                )
                assert a["inside"]["maximum"] == 0 and a["question"]["maximum"] == 0
                assert (
                    a["reply"]["first"] == t
                    and a["post"]["first"] == t
                    and a["reply"]["until_block"]["maximum"] == 0
                )
                if record is not None:
                    assert a["reply"]["future"]["maximum"] == 0
                result["edits"].append(a)
            # Current sensory token changes at t. The upper layers are not altered directly.
            x = ev["e"].clone()
            x[0, t] = x[0, t - 1]
            ctrl, _ = observe(model, cfg, ev, held=st, extra=x)
            assert torch.equal(ctrl["question"][:t], v["question"][:t])
            a["positive_control"] = float((ctrl["question"][t] - v["question"][t]).abs().max())
            assert a["positive_control"] > 0
            note(i, t, a["question"]["maximum"], a["reply"]["future"]["maximum"], a["post"]["next"]["ratio"])
    result["broken_first64_equal"] = [bool(np.array_equal(x[:64], noise[0][:64])) for x in noise]
    result["broken_first256_equal"] = [bool(np.array_equal(x[:256], noise[0][:256])) for x in noise]
    dump("reentry", result)


if __name__ == "__main__":
    main()

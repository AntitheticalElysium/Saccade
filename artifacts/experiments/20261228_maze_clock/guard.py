"""Compare selected paths on identical, genuinely populated AP1.6 histories at both lengths."""

import sys
import gc
import numpy as np
import torch
from runtime import M, TR, D, FAST, check, save, configuration, install, optimized
import card


def tags(names):
    for code in names:
        yield code


def size(v):
    return v.numel() * v.element_size()


def stage(m, cfg, parts, b, n, mode, past=True, changed=False, seed=38751):
    dev = next(m.parameters()).device
    # The group weights are updated at every loss call, even on an unoptimized
    # model. Every trial and future intervention starts with the SAME averages.
    if not hasattr(m, "_before"):
        m._before = {name: v.detach().clone() for name, v in m.named_buffers()}
    with torch.no_grad():
        for name, value in m.named_buffers():
            value.copy_(m._before[name])
    f = m.denoiser.place.fields
    m.zero_grad(set_to_none=True)
    f.join(25_600_000)
    f.watching = False
    torch.manual_seed(seed)
    store = m.denoiser.place.store(b, n + 8 + 192, dev, blank=8)
    carry = m.belief.initial(b, dev)
    cache = torch.zeros(b, 9, 256, device=dev)
    record = m.record.zero(b, dev)

    def start(c):
        with torch.no_grad():
            v = {
                k: torch.as_tensor(c[k][:, 7:9], device=dev)
                for k in ("reward", "terminated", "first", "valid", "prev_action")
            }
            m.denoiser.place.settle(
                store, v, 1, m.outcome.surprise(cache[:, -1], v["reward"][:, 1], v["terminated"][:, 1])
            )

    def sample(i, width):
        return {k: v[:b, : 8 + width].copy() for k, v in parts[i].items()}

    with torch.no_grad(), install(FAST):
        for i in range(2 if past else 0):
            c = sample(i, 64)
            start(c)
            _, carry, cache, record = TR.p1_losses(
                m, c, carry, cache, cfg, np.zeros(b, bool), 0, record, store
            )
            store.t += 64
    c = sample(2 if past else 0, n)
    start(c)
    hits = (m.belief.recollection.past(store).born >= 0).sum(1).tolist()
    assert hits == [128 if past else 0] * b
    if changed:
        j = 8 + n // 2
        for k in ("frames", "position", "felt"):
            c[k][0, j + 1 :] = c[k][1, j + 1 :]
        c["reward"][0, j + 1 :] += 1
        c["action"][0, j:] = (c["action"][0, j:] + 1) % 6
        c["prev_action"][0, j + 1 :] = c["action"][0, j:-1]
    capture = []

    def observe(_, arg, y):
        if not capture:
            capture.append(torch.cat([t.detach().float().cpu().flatten(2) for t in y], -1))

    hook = m.denoiser.register_forward_hook(observe)
    logs = []
    try:
        torch.manual_seed(4270)
        with install(FAST), optimized(mode):
            terms, *_ = TR.p1_losses(m, c, carry, cache, cfg, np.zeros(b, bool), 0, record, store, aside=logs)
            val = m.harmoniser(TR.groups(terms)) + terms["movement"] + terms["distance"] + terms["noise"]
            f.felt.clear()
            val.backward()
    finally:
        hook.remove()
    out = {
        k: (v.grad.detach().float().cpu().reshape(-1) if v.grad is not None else torch.zeros(v.numel()))
        for k, v in m.named_parameters()
    }

    def sel(p):
        return torch.cat([v for k, v in out.items() if k.startswith(p)])

    values = dict(
        prediction=capture[0],
        belief=logs[0]["before"].cpu().float(),
        all=torch.cat(list(out.values())),
        objective=val.detach().reshape(1).cpu().float(),
        terms=torch.stack([v.detach().float().cpu() for v in terms.values()]),
        denoiser=sel("denoiser."),
        recurrent=sel("belief."),
        tokens=sel("perception."),
        reader=sel("denoiser.place."),
        value=store.value[:, :, store.t : store.t + n].detach().cpu().float(),
    )
    for k in range(3):
        who = f"belief.recollection.question.{k}."
        values["query" + str(k)] = torch.cat(
            [v for name, v in out.items() if name.startswith(who) and ".norm." not in name]
        )
        values["answer" + str(k)] = torch.cat(
            [v.reshape(3, -1)[k] for name, v in out.items() if name.startswith("belief.recollection.view.")]
        )
    assert all(torch.isfinite(t).all() for t in values.values())
    if past:
        assert min(values[k].norm() for k in values if k.startswith(("answer", "query"))) > 0
    return values


def diff(new, old):
    out = {}
    for k, x in new.items():
        y = old[k]
        a = x - y
        r = 0.0
        if k == "terms":
            r = float((a.abs() / y.abs().clamp(min=0.001)).max())
        out[k] = [float(a.norm() / y.norm().clamp(min=1e-12)), float(a.abs().max()), r]
    return out


def run(name, options, leak=False):
    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.865)
    torch.manual_seed(1)
    cfg = configuration()
    model = M.M0(cfg)
    assert all("executed" in k for k in card.lend(model))
    model.cuda().train()
    model.denoiser.checkpoint = True
    data = D.Streams(D.load_split(cfg)["train"][:64], 2, 8, 3, None)
    parts = [data.next(n) for n in (64, 64, 256)]
    table = {"options": options, "leak": leak, "cases": {}}
    for n in [64, 256]:
        full = {}
        gc.collect()
        torch.cuda.empty_cache()
        ref = stage(model, cfg, parts, 2, n, "reference")
        for tag in ["reference", *options]:
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            trial = stage(model, cfg, parts, 2, n, tag)
            delta = diff(trial, ref)
            body = full[tag] = dict(delta=delta, peak=torch.cuda.max_memory_allocated() / 2**30)
            if leak and tag != "reference":
                moved = stage(model, cfg, parts, 2, n, tag, changed=True)
                body["early"] = [
                    float((trial[k][:, : n // 2 + 1 + p] - moved[k][:, : n // 2 + 1 + p]).abs().max())
                    for k, p in [("prediction", 8), ("belief", 0)]
                ]
                body["late"] = float(
                    (trial["prediction"][:, n // 2 + 9 :] - moved["prediction"][:, n // 2 + 9 :]).norm()
                    / trial["prediction"][:, n // 2 + 9 :].norm()
                )
                del moved
            body["pass"] = (
                delta["prediction"][0] < 0.012
                and delta["all"][0] < 0.08
                and delta["objective"][0] < 0.005
                and ("early" not in body or (max(body["early"]) < 5e-5 and body["late"] > 0.05))
            )
            print(
                n,
                tag,
                body["pass"],
                {
                    k: round(x[0], 5)
                    for k, x in delta.items()
                    if k in ["prediction", "all", "objective", "recurrent", "tokens", "reader"]
                },
                body.get("early"),
                flush=True,
            )
            del trial
            table["cases"][n] = full
            save(name, table)
        del ref


if __name__ == "__main__":
    run(sys.argv[1], [s for s in sys.argv[2:] if s != "leak"], "leak" in sys.argv)

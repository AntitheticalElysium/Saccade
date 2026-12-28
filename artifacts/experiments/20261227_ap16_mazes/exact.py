"""Are Codex's speed-ups lossy? Every version of AP1.6's step rounds its numbers to 16 bits, so any two of them differ a little, and that difference alone says nothing. The exact answer does: the same step by the
package's plain formulas in 32 bits (Mamba's kernel can only round, so its formula stands in for it). Four ways, on the same weights, memories, games and noise: exact, plain, first (the options of the Craftax AP1), new (Codex's
newest ones on top of those, 20261228_maze_clock, as fast.py runs them).

Said before any result: a version that dropped or approximated something would lie further from the exact answer than the plain one does, and its error would stay when gradients are averaged over batches, where rounding fades.
So `new` is called lossless if, at 64 and at 256 steps, its error is at most 1.25 times the plain version's, on the predictions, the beliefs, the gradient of a batch and the averaged gradient.

    bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/exact.py        # about two minutes, and only while nothing else runs on the card
"""
import inspect, json, sys, time
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import numpy as np

from fast import D, FAST, HERE, M, TR, chosen, configuration, install, torch
from card import lend

sys.path.append(str(HERE.parent / "20261223_writer_review"))
from cpu import cpu

P, PARTS = 8, ("denoiser.", "denoiser.place.", "belief.", "belief.recollection.", "perception.")


def formula():
    """Mamba's recurrence by its formula (Codex's processor twin of the kernel), without its imitation of the kernel's rounding."""
    text = inspect.getsource(cpu)
    for old, new in ((".bfloat16().float()", ".float()"), ("(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))")):
        assert old in text
        text = text.replace(old, new)
    space = dict(cpu.__globals__)
    exec(text, space)

    def forward(self, x, carry, seq_idx=None, backend=None):
        with torch.device(x.device):
            return space["cpu"](self, x, carry, seq_idx)
    return forward


@contextmanager
def way(name, cfg, n):
    refreshed = install("refresh" if n > 64 else "base")                 # in long blocks, what Mamba may ask is renewed every 64 steps, whatever the version
    exact = patch.object(M.FunctionalMamba3, "forward", formula()) if name == "exact" else nullcontext()
    with exact, patch.dict(cfg["p1"], precision="fp32" if name == "exact" else "bf16_autocast"), dict(exact=refreshed, plain=refreshed, first=install(FAST), new=chosen())[name]:
        yield


def settle(m, c, cache, store):
    now = {k: torch.as_tensor(c[k][:, P - 1:P + 1], device="cuda") for k in ("reward", "terminated", "first", "valid", "prev_action")}
    with torch.no_grad():
        m.denoiser.place.settle(store, now, 1, m.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))


def run(n, lanes, draws, note):
    cfg = configuration()
    torch.manual_seed(1)
    m = M.M0(cfg)
    lend(m)                                                              # the pilot's weights: gates that are open, memories worth asking
    m = m.cuda().train()
    m.denoiser.checkpoint = True
    m.denoiser.place.fields.join(cfg["p1"]["frames"])                    # every field in use
    buffers = {k: v.clone() for k, v in m.named_buffers()}
    data = D.Streams(D.load_split(cfg)["train"][:64], lanes, P, 7, None)
    boot, late = np.arange(lanes) % 2 == 1, cfg["shortcut"]["bootstrap_start"]      # with two lanes, one of them learns the long jumps
    names, sums = ("exact", "plain", "first", "new"), {}
    err = {k: [] for k in names[1:]}
    where = {}
    at = 0
    for k, v in m.named_parameters():
        where[k], at = slice(at, at + v.numel()), at + v.numel()
    part = {p: torch.cat([torch.arange(s.start, s.stop) for k, s in where.items() if k.startswith(p)]) for p in PARTS}
    rel = lambda a, b: float((a - b).norm() / b.norm())
    for d in range(draws):
        store = m.denoiser.place.store(lanes, 2 * 64 + n + P, "cuda", blank=P)
        carry, cache, record = m.belief.initial(lanes, "cuda"), torch.zeros(lanes, P + 1, 256, device="cuda"), m.record.zero(lanes, "cuda")
        with torch.no_grad(), install(FAST):                             # what was lived before: two blocks of 64 steps to remember
            for _ in range(2):
                c = data.next(64)
                settle(m, c, cache, store)
                _, carry, cache, record = TR.p1_losses(m, c, carry, cache, cfg, boot, late, record, store)
                store.t += 64
        c = data.next(n)
        settle(m, c, cache, store)
        got = {}
        for name in names:
            with torch.no_grad():
                for k, v in m.named_buffers():
                    v.copy_(buffers[k])
            m.zero_grad(set_to_none=True)
            out, aside = [], []
            hook = m.denoiser.register_forward_hook(lambda _, a, y: out.extend(z.detach().float().cpu() for z in y))
            torch.manual_seed(900 + d)
            torch.cuda.synchronize(), torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with way(name, cfg, n):
                terms, *_ = TR.p1_losses(m, c, carry, cache.clone(), cfg, boot, late, record.clone(), store.clone(), aside=aside)
                loss = m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"] + terms["distance"]
                m.denoiser.place.fields.felt.clear()
                loss.backward()
            torch.cuda.synchronize()
            hook.remove()
            g = torch.cat([torch.zeros(v.numel()) if v.grad is None else v.grad.flatten().float().cpu() for v in m.parameters()])
            got[name] = dict(predictions=torch.cat([o.flatten() for o in out]), beliefs=aside[0]["before"].cpu(), gradient=g, losses=torch.tensor([float(v) for v in terms.values()]),
                             seconds=time.time() - t, gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            sums[name] = sums.get(name, 0) + g.double()
        for name in names[1:]:
            a, b = got[name], got["exact"]
            err[name].append({**{k: rel(a[k], b[k]) for k in ("predictions", "beliefs", "gradient")}, "loss_worst": float(((a["losses"] - b["losses"]).abs() / b["losses"].abs().clamp(min=1e-3)).max()),
                              **{"gradient " + p: rel(a["gradient"][i], b["gradient"][i]) for p, i in part.items()}})
        note.setdefault("seconds", []).append({k: round(v["seconds"], 2) for k, v in got.items()})
        note.setdefault("gib", []).append({k: round(v["gib"], 2) for k, v in got.items()})
        note.setdefault("new_against_first", []).append({k: rel(got["new"][k], got["first"][k]) for k in ("predictions", "beliefs", "gradient")})
    table = {name: {k: float(np.mean([e[k] for e in rows])) for k in rows[0]} | {"averaged gradient": rel(sums[name], sums["exact"])} | {"averaged " + p: rel(sums[name][i], sums["exact"][i]) for p, i in part.items()}
             for name, rows in err.items()}
    note.update(steps=n, lanes=lanes, draws=draws, error=table, each=err)
    print(n, "steps, error against the exact answer")
    for k in table["new"]:
        print(f"  {k:32s}" + "".join(f"{name} {table[name][k]:.5f}   " for name in table) + f"new / plain {table['new'][k] / table['plain'][k]:.2f}", flush=True)
    return all(table["new"][k] <= 1.25 * table["plain"][k] for k in ("predictions", "beliefs", "gradient", "averaged gradient"))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(.868)
    TR.pin_kernels()
    kept = {}
    for n, lanes, draws in ((64, 2, 8), (256, 1, 6)):
        kept[n] = {}
        kept[n]["lossless"] = run(n, lanes, draws, kept[n])
        (HERE / "exact.json").write_text(json.dumps(kept, indent=1) + "\n")
        print(n, "lossless" if kept[n]["lossless"] else "NOT lossless by the mark", kept[n]["seconds"][-1], kept[n]["gib"][-1], flush=True)
        torch.cuda.empty_cache()

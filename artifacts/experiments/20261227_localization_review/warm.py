"""Stress real AP1.6 questions against a non-empty prior under the two gradient paths."""

from pathlib import Path
import sys
import json
import gc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261227_ap16_mazes"))
import card as A  # noqa: E402
from base import M, D, TR, FAST, torch, install, configuration  # noqa: E402
import numpy as np  # noqa: E402


def main():
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.82)
    TR.pin_kernels()
    cfg = configuration()
    torch.manual_seed(1)
    m = M.M0(cfg)
    missing = A.lend(m)
    assert all("executed" in n for n in missing)
    m.to(dev).train()
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    m.denoiser.place.fields.join(25600000)
    m.denoiser.place.fields.watching = False
    b = m.belief
    data = D.Streams(D.load_split(cfg)["train"][:64], 2, 8, 1, None)
    parts = [data.next(s) for s in [64, 64, 256]]

    def execute(n, warm, mode):
        m.zero_grad(set_to_none=True)
        torch.manual_seed(354)
        cache = torch.zeros(2, 9, 256, device=dev)
        carry = b.initial(2, dev)
        record = m.record.zero(2, dev)
        store = m.denoiser.place.store(2, n + 8 + 128, dev, blank=8)
        with torch.no_grad(), install("base"):
            for step in range(2 if warm else 0):
                c0 = parts[step]
                now = {
                    k: torch.as_tensor(c0[k][:, 7:9], device=dev)
                    for k in ("reward", "terminated", "first", "valid", "prev_action")
                }
                store_parent = m.denoiser.place
                store_parent.settle(
                    store,
                    now,
                    1,
                    m.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]),
                )
                _, carry, cache, record = TR.p1_losses(
                    m, c0, carry, cache, cfg, np.zeros(2, bool), step, record, store
                )
                store.t += 64
        d = {k: v[:, : 8 + n].copy() for k, v in parts[2 if warm else 0].items()}
        assert d["frames"].shape[1] == 8 + n
        with torch.no_grad():
            now = {
                k: torch.as_tensor(d[k][:, 7:9], device=dev)
                for k in ("reward", "terminated", "first", "valid", "prev_action")
            }
            m.denoiser.place.settle(
                store, now, 1, m.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1])
            )
            allowed = (b.recollection.past(store).born >= 0).sum(1).tolist()
            assert allowed == ([128, 128] if warm else [0, 0]), allowed
        x = []
        torch.manual_seed(443)
        with install(mode):
            terms, *_ = TR.p1_losses(m, d, carry, cache, cfg, np.zeros(2, bool), 0, record, store, aside=x)
            val = m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"] + terms["distance"]
            val.backward()
        g = {
            k: v.grad.detach().flatten().float().cpu() for k, v in m.named_parameters() if v.grad is not None
        }
        values = {
            "all": torch.cat(list(g.values())),
            "belief": x[0]["before"].cpu().float(),
            "loss": val.detach().cpu().reshape(1),
        }
        for k in range(3):
            pre = f"belief.recollection.question.{k}."
            values[f"q{k}"] = torch.cat([z for key, z in g.items() if key.startswith(pre)])
            values[f"address{k}"] = torch.cat(
                [z for key, z in g.items() if key.startswith(pre) and ".norm." not in key]
            )
            values[f"value{k}"] = torch.cat(
                [z.view(3, -1)[k] for key, z in g.items() if key.startswith("belief.recollection.view.")]
            )
        assert all(torch.isfinite(z).all() for z in values.values())
        return values, allowed

    out = {}
    for n, warm in [(64, False), (64, True), (256, True)]:
        torch.cuda.reset_peak_memory_stats()
        baseline = "base" if n == 64 else "refresh"
        ref, prior = execute(n, warm, baseline)
        q, _ = execute(n, warm, baseline + "+bmm" if n != 64 else "bmm")
        fast, _ = execute(n, warm, FAST)
        res = dict(prior=prior, plain={}, product={}, all_fast={})
        for name, y in ref.items():
            res["plain"][name] = y.norm().item()
            for mode, z in [("product", q[name]), ("all_fast", fast[name])]:
                res[mode][name] = dict(
                    scale=z.norm().item(),
                    difference=(z - y).norm().item() / max(1.0e-12, y.norm().item()),
                )
        for k in range(3):
            if warm:
                assert (
                    min(
                        res[mode][f"{group}{k}"]["scale"]
                        for mode in ["product", "all_fast"]
                        for group in ["address", "value"]
                    )
                    > 0
                )
            else:
                assert res["plain"][f"address{k}"] == res["plain"][f"value{k}"] == 0
        res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        key = f"{n}_{'warm' if warm else 'empty'}"
        print(key, prior, round(res["peak_gib"], 3), res["all_fast"]["all"], flush=True)
        out[key] = res
        (HERE / "warm.json").write_text(json.dumps(out, allow_nan=False, indent=1) + "\n")
        del ref, q, fast
        gc.collect()


if __name__ == "__main__":
    main()

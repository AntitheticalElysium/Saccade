"""Cross the listener and the recurrent world with earlier sensory evidence held fixed. No fitting."""

from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
import json, sys, time
from base29 import HERE, RUN, save, sha, torch, np, TR, GPU
import core29 as C
import curve29 as Q
import evaluate29 as E
import reward29 as D
from score29 import result, selection
from sharing29 import check

NAMES = ("parent", "continued", "message_only", "both")


@torch.no_grad()
def prices(model, head, arm, obs, listener=True):
    # No use of the image being priced. The neural predicted state already precedes this input.
    with nullcontext() if listener else patch.object(C.Route, "hear", lambda self, m, args, y: y):
        hist = Q.without_drawing(model, head, arm, obs)
    pos = model.outcome.bin_of(torch.tensor(1.0, device=C.DEV)).item()
    neg = model.outcome.bin_of(torch.tensor(0.0, device=C.DEV)).item()
    assert pos != neg
    lines = []
    outcome = obs[0]["reward"][:, C.P :]
    with TR.autocast(C.DEV, model.cfg):
        for t in range(0, outcome.shape[1], 64):
            pred = hist["prior"][:, t : t + 64]
            vec = model.outcome.features(pred, None)
            all_logits = model.outcome.bin_logp(vec)
            label = outcome[:, t : t + 64]
            yes = all_logits[..., pos]
            no = all_logits[..., neg]
            real = torch.where(label > 0, yes, no)
            absent = all_logits.exp()
            absent[..., pos] = 0
            absent[..., neg] = 0
            lines.append(torch.stack([real, yes.exp(), absent.sum(-1)], -1))
    full = torch.cat(lines, 1)
    gap = float((full[..., 0] - hist["forecast"].float()).abs().max())
    assert gap < 1.0e-5, gap
    return full[:, 1:].float().cpu().numpy()


def run(names, modes):
    assert GPU
    TR.pin_kernels()
    parent, head0, arm0, _ = E.opened("study.json", "parent")
    arms = {k: E.opened("study.json", k) for k in names}
    tic = time.monotonic()
    for m in modes:
        path = RUN / ("pay-" + m)
        path.mkdir(exist_ok=True)
        cases = E.cases("dev")
        for start in range(0, 96, 2):
            check()
            ids = cases[start : start + 2]
            data = C.block([(g, j, m, 28439) for g, j in ids])
            shared = None
            for name, (learned, head, arm, ck) in arms.items():
                out = path / f"{name}-{start}.npz"
                sig = json.dumps(
                    dict(
                        model=ck,
                        ids=ids,
                        mode=m,
                        source=sha(__file__),
                        base=E.SHA,
                        functions=E.source(),
                        fast=sha(HERE / "curve29.py"),
                    ),
                    sort_keys=True,
                )
                if out.exists():
                    with np.load(out) as z:
                        assert str(z["sig"]) == sig
                    continue
                if shared is None:
                    shared = prices(parent, head0, arm0, data)
                check()
                new = prices(learned, head, arm, data, False)
                check()
                message = prices(parent, head, arm, data)
                check()
                both = prices(learned, head, arm, data)
                cost = np.stack([shared, new, message, both], axis=1)
                gap = 0.0
                for j, (g, t) in enumerate(ids):
                    for who, k in (("parent", 0), (name, 3)):
                        with np.load(RUN / "evaluation-dev" / f"study-{who}" / f"{m}-{g}-{t}.npz") as old:
                            assert np.array_equal(
                                data[0]["reward"][j, C.P + 1 :].cpu().numpy(), old["reward"][1:]
                            )
                            gap = max(
                                gap, float(np.max(np.abs(old["likelihood"][1:] - cost[j, k, :, 0])))
                            )
                assert gap < 1.0e-5, gap
                with out.with_suffix(".part").open("wb") as f:
                    np.savez(f, sig=sig, gap=gap, cost=cost)
                out.with_suffix(".part").replace(out)
            if start % 8 == 0:
                print(m, start, round(time.monotonic() - tic, 1), flush=True)


def score(agent, mode):
    values = {}
    largest = 0.0
    versions = set()
    for a in range(0, 96, 2):
        with np.load(RUN / ("pay-" + mode) / f"{agent}-{a}.npz") as item:
            sig = json.loads(str(item["sig"]))
            assert sig["source"] == sha(__file__)
            largest = max(largest, float(item["gap"]))
            for j, who in enumerate(sig.pop("ids")):
                values[tuple(who)] = item["cost"][j]
            versions.add(json.dumps(sig, sort_keys=True))
    assert len(versions) == 1 and len(values) == 96
    cost = np.stack([values[k] for k in selection("dev")]).astype(float)
    loss = -cost[..., 0]
    yes = cost[..., 1]
    assert np.allclose(loss[:, 0], D.saved("study-parent", mode), atol=1.0e-5)
    assert np.allclose(loss[:, 3], D.saved("study-" + agent, mode), atol=1.0e-5)
    extra = cost[..., 2]
    out = dict(
        original_gap=largest,
        mean_other_bins=extra.mean((0, 2)),
        peak_other_bin=extra.max(),
        source=json.loads(versions.pop()),
    )
    for test in (
        "overall",
        "paid",
        "zero",
        "before1",
        "near",
        "elsewhere",
        "correct_first",
        "wrong_first",
        "zero_clear",
        "zero_touch",
    ):
        m = D.truth()[test]
        row = out[test] = {}
        scores = [D.masked(loss[:, k], m) for k in range(4)]
        for k, key in enumerate(NAMES):
            row[key] = dict(
                loss=result(scores[k], scores[0]),
                forecast=result(D.masked(yes[:, k], m), D.masked(yes[:, 0], m)),
                predicts=int(((yes[:, k] > 0.5) & m).sum()),
            )
        row["live_cost"] = result(scores[3], scores[1])
        # Decompose the change with each component entered first and last.
        base, core, signal, all_ = scores

        def contrast(z):
            return result(
                np.stack([base[:, 0], z[:, 1] / 2], 1), np.stack([base[:, 0], np.zeros(len(m))], 1)
            )["difference"]

        row["input"] = contrast(signal - base + all_ - core)
        row["recurrent"] = contrast(core - base + all_ - signal)
        assert np.isclose(row["input"][0] + row["recurrent"][0], row["both"]["loss"]["difference"][0])
    print(
        agent,
        mode,
        largest,
        [round(out["overall"][k]["loss"]["left"], 6) for k in NAMES],
        out["peak_other_bin"],
    )
    save(f"outcome_path_{agent}_{mode}", out)


if __name__ == "__main__":
    names = sys.argv[2].split(",")
    modes = sys.argv[3].split(",")
    if sys.argv[1] == "run":
        run(names, modes)
    else:
        for agent in names:
            for mode in modes:
                score(agent, mode)

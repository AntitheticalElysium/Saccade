"""Controlled continuation of the two reader adapters with genuine sampled TRAIN latents."""
import argparse
from copy import deepcopy
import json

import torch

from .one_step import SOURCE
from .play import load_reader
from .reader_audit import G, losses, evaluate, saved_dreams, predicts, score
from .temporal import REFIT, RUN, Adapter, HISTORY, mapped

from saccade import data as D


def load_adapters(base, suffix):
    reader = load_reader(REFIT.HERE / "run" / base / "reader.pt")
    loaded = {}
    for name in ("frame", "causal"):
        p = RUN / f"{base}-{name}{suffix}.pt"
        state = torch.load(p, map_location="cpu", weights_only=True)
        if state["reader_sha256"] != reader.bundle_sha256:
            raise ValueError("Adapter and checkpoint reader differ")
        a = Adapter().eval().requires_grad_(False)
        a.load_state_dict(state["adapter"])
        loaded[name] = a
    return reader, loaded


def truth(rows):
    return {k: torch.cat([r[k] for r in rows]) for k in ("points", "scared", "phase", "lives")}


def train(reader, initial, label, count):
    by_cohort = torch.load(RUN / f"{label}-one-step-train.pt", map_location="cpu", weights_only=True)
    rows = [r for v in by_cohort.values() for r in v]
    y = truth(rows)
    coords, fear = y["points"], y["scared"]
    targets = (*REFIT.TRACK.target(coords[:, 0]), *G.targets(coords[:, 1:].numpy(), fear.numpy()), y["phase"], y["lives"])
    real = mapped(reader, torch.stack([r["real"] for r in rows]))
    dream = mapped(reader, torch.stack([r["dream"] for r in rows]))
    for name, net in initial.items():
        g = torch.Generator().manual_seed(31721)
        adapted = deepcopy(net).train().requires_grad_(True)
        optimizer = torch.optim.AdamW(adapted.parameters(), lr=2e-4, weight_decay=.01)
        for _ in range(count):
            ix = torch.randint(len(rows), (24,), generator=g)
            use = torch.rand((len(ix), 1, 1, 1), generator=g) < .60
            z = torch.where(use, dream[ix], real[ix])
            if name == "frame":
                z = z[:, -1:].expand(-1, HISTORY, -1, -1)
            loss = losses(reader, adapted, z, [t[ix] for t in targets])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), 2.)
            optimizer.step()
        torch.save(dict(world_sha256=reader.world_sha256, reader_sha256=reader.bundle_sha256,
                        adapter=adapted.state_dict(), frames=HISTORY if name == "causal" else 1),
                   RUN / f"{label}-{name}-native.pt")
    return {k: len(v) for k, v in by_cohort.items()}


@torch.inference_mode()
def one_steps(reader, adapters, label):
    saved = torch.load(RUN / f"{label}-one-step.pt", map_location="cpu", weights_only=True)
    result = {}
    for kind in ("real", "dream"):
        result[kind] = {}
        for cohort, rows in saved.items():
            h = mapped(reader, torch.stack([row[kind] for row in rows]))
            t = {k: torch.cat([r[k] for r in rows]).numpy() for k in ("points", "scared", "phase")}
            result[kind][cohort] = {}
            for mode in ("raw", "frame", "causal", "causal_no_past"):
                preds = predicts(reader, adapters.get("causal" if mode == "causal_no_past" else mode), mode, h)
                results = {}
                for i, r in enumerate(preds):
                    score({k: v[i:i+1] for k, v in t.items()}, [r], results)
                result[kind][cohort][mode] = results
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="step2500", choices=SOURCE.CPS)
    p.add_argument("--updates", type=int, default=120)
    args = p.parse_args()
    torch.set_num_threads(2)
    label = args.label
    reader, orig = load_adapters(label, "")
    train_counts = train(reader, orig, label, args.updates)
    print("Native train", train_counts, flush=True)
    reader, adapted = load_adapters(label, "-native")
    checkpoint = torch.load(SOURCE.CPS[label], map_location="cpu", mmap=True, weights_only=False)
    eps = D.load_split(checkpoint["cfg"])["dev"]
    results = {"training_rows": train_counts, "one_step": one_steps(reader, adapted, label)}
    for mode in ("uniform", "eye20") if label == "step2500" else ("uniform",):
        read, detail = evaluate(reader, adapted, saved_dreams(label, mode, eps), dream=True)
        results[mode], results[mode + "_clips"] = read["dream"], detail
    (RUN / f"{label}-native.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

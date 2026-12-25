"""Matched head learning only. Replay the canonical fitting code on the same natural moment and crop tapes."""

from pathlib import Path
from types import SimpleNamespace
import time, json, gc
import numpy as np, torch, yaml
from saccade.predictive_eye import Controller
from saccade.gaze_rollout import LookHead

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "20261217_active_recollection/run"
CFG = yaml.safe_load((ROOT.parents[2] / "saccade/m0.yaml").read_text())["fixation"]["predictive_eye"]
SEEDS = range(9217, 9220)


def get(s, k):
    return np.load(OLD / f"cached_{s}/{k}.npy", mmap_mode="c")


def windows(s, k):
    return torch.from_numpy(np.load(OLD / f"feats_{s}_{k}.npy", mmap_mode="c"))


def fit(spec, seed):
    t = time.monotonic()
    torch.manual_seed(seed + 73091)
    model = LookHead(512)
    c = SimpleNamespace(
        candidate=model,
        mean=torch.zeros(512),
        std=torch.ones(512),
        scale=torch.ones(2),
        device=torch.device("cpu"),
        opt=torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.05),
        updates=0,
        version=0,
    )
    x = windows("train", spec)
    j = get("train", "multi")[:, :, 0]
    np.testing.assert_allclose(j, get("train", "outcome") + get("train", "continuation"), atol=2e-6)
    y = torch.tensor(np.stack([j, get("train", "visual")], axis=-1)).float()
    assert x.shape == (8185, 49, 512) and y.isfinite().all()
    packet = CFG["sites"]
    n = (CFG["bootstrap_sites"] + packet - 1) // packet * packet
    assert (n, packet, CFG["bootstrap_alternatives"]) == (608, 16, 49)
    rng = np.random.default_rng(seed + 111)
    ids = torch.tensor(rng.permutation(len(x))[: len(x) // packet * packet])
    anchor = x[ids[:n]], y[ids[:n]]
    initial = Controller.fit(
        c, anchor, CFG["bootstrap_steps"], torch.Generator().manual_seed(seed), initialize=True
    )
    losses = []
    tape = []
    for k, ix in enumerate(ids[n:].split(packet)):
        loc = torch.tensor(rng.random((packet, 49)).argsort(1)[:, :4])
        rows = (x[ix[:, None], loc], y[ix[:, None], loc])
        tape.append(loc)
        loss = Controller.fit(
            c, rows, CFG["head_steps"], torch.Generator().manual_seed(seed + k + 20000), replay=anchor
        )
        losses.append(loss)
    assert np.isfinite(losses).all()
    test = {}
    with torch.no_grad():
        for typ in [spec, "history"] if spec == "full" else [spec]:
            feat = windows("dev", typ)
            test[typ] = torch.cat([model((f.float() - c.mean) / c.std) for f in feat.split(64)]).numpy()
            assert np.isfinite(test[typ]).all()
    store = ROOT / "run" / f"{spec}{seed}.pt"
    torch.save(dict(head=model.state_dict(), mean=c.mean, std=c.std, scale=c.scale, seed=seed), store)
    np.savez_compressed(store.with_suffix(".npz"), order=ids.numpy(), crops=torch.stack(tape).numpy(), **test)
    result = dict(
        spec=spec,
        seed=seed,
        bootstrap=initial,
        updates=c.updates,
        steps=c.version,
        loss=float(np.mean(losses[-50:])),
        seconds=time.monotonic() - t,
        scale=c.scale.tolist(),
        n=len(ids),
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = []
    for seed in SEEDS:
        for name in ["current", "history", "full"]:
            out.append(fit(name, seed))
            (ROOT / "training.json").write_text(json.dumps(out, indent=1) + "\n")
            gc.collect()

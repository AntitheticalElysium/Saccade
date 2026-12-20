"""Independent noise and duplicate-window control. TRAIN only. No selection by unseen reward."""

from net import ROOT, RUN, torch, np, save, gen, M, ckpt, cast, DEV
from continue_world import D, labels
from evaluate import load, cast_for
from agent import Actor, Selector, Execution, randomness
from coach import merge, teach, current, start, random_teacher
import sys, time, json


@torch.no_grad()
def run(device):
    cpu = device.type == "cpu"
    if cpu:
        from importlib import import_module

        M.FunctionalMamba3.forward = import_module(
            "artifacts.experiments.20261119_increment_localization.localize"
        ).mamba3_cpu
    else:
        from net import setup

        setup()
    torch.set_num_threads(2)
    torch.manual_seed(3349)
    m, body, eye, step = load("motors", device)
    eps = D.load_split(m.cfg)["train"]
    off, exo, act = labels("train", eps)
    games = [e for e in np.random.default_rng(484771).permutation(len(eps)) if eps[e].T >= 65][:96]
    a = Actor(m, body, eye, device, share=1.0)
    results = {k: [] for k in body}
    data = []
    starttime = time.monotonic()
    for lo in range(0, len(games), 16):
        g = games[lo : lo + 16]
        engine = Execution(a, len(g), graph=False)
        tape = [[(e, i + 1, t, 1, 1) for t in range(65)] for i, e in enumerate(g)]
        rows = D.gather(eps, tape, sensor=m.cfg["memory"]["sensor"])
        args = []
        for t in range(65):
            fields = [
                torch.tensor(rows[k][:, t], device=device)
                for k in (
                    "frames",
                    "reward",
                    "terminated",
                    "action",
                    "first",
                    "episode",
                    "position",
                    "prev_action",
                    "ts",
                )
            ]
            here = torch.arange(len(g), device=device) if t in (14, 30, 46, 62) else None
            with cast_for(device):
                *_, snap, place = engine.advance(*fields, randomness(len(g), 19471 + 100 * lo + t, device), here)
            if snap is not None:
                args.append(snap)
                data.extend(zip(g, [t] * len(g), ~exo[off[g] + t], act[off[g] + t]))
        args = merge(args)
        alt = list(args)
        extras = randomness(len(args[0]), 918001 + lo, device)
        alt[13:16] = extras[:3]
        q, _, _ = random_teacher(len(args[0]), 8, 113 + lo, device)
        q = torch.cat([q, q[:, 0:1]], 1)
        for trial in (args, alt):
            sample = {k: [] for k in results}
            for i in range(0, len(q), 8):
                subset = [v[i : i + 8] for v in trial]
                with cast_for(device):
                    before = start(a, subset)
                    after = current(a, subset, before, q[i : i + 8])
                    for k, v in after.policy.items():
                        lp = (
                            v[:, :, 0]
                            .log_softmax(-1)
                            .gather(2, subset[3][:, None, None].expand(-1, 9, 1))[:, :, 0]
                        )
                        sample[k].append(lp.cpu().numpy())
            for k in results:
                results[k].append(np.vstack(sample[k]))
        if not lo:
            print("first", step, time.monotonic() - starttime, flush=True)
    meta = np.array(data)
    keep = meta[:, 2].astype(bool)
    out = {}
    packed = {}
    for k, blocks in results.items():
        l = np.stack([np.vstack(blocks[i::2]) for i in range(2)], axis=1).astype(float)
        packed[k] = l
        m = l[keep]
        same = np.abs(m[:, :, 0] - m[:, :, -1])
        q = m[:, :, :8]
        v = q - q.mean(2, keepdims=True)
        rms = np.sqrt((v**2).mean((1, 2)))
        corr = (v[:, 0] * v[:, 1]).sum(1) / (
            np.linalg.norm(v[:, 0], axis=1) * np.linalg.norm(v[:, 1], axis=1)
        ).clip(min=1e-12)
        chosen = q[:, 1][np.arange(len(q)), q[:, 0].argmax(1)] - q[:, 1].mean(1)
        out[k] = dict(
            logp=float(q.mean()),
            rms=float(np.sqrt(np.mean(v**2))),
            median=float(np.median(rms)),
            mean_corr=float(corr.mean()),
            cross_best=float(chosen.mean()),
            same_peak=float(same.max()),
            n=int(len(q)),
        )
        if k == "prior":
            assert np.max(np.abs(v)) < 1.0e-5
    key = f"dose_{device}_{step}"
    save(key, out)
    np.savez_compressed(ROOT / (key + ".npz"), meta=meta, **packed)
    print(key, out, flush=True)


if __name__ == "__main__":
    run(torch.device(sys.argv[1]))

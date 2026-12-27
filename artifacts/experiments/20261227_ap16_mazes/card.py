"""AP1.6's checks on the card, before the launch, and only while nothing else runs there (Codex's guard refuses otherwise). After Codex's own checks for the Craftax AP1 (20261227_ap1_shared: check, rehearsal, price).

    G="bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/card.py"
    $G agree      # the faster operations against the plain ones, answers and gradients, at 64 and 256 steps; and nothing of the future in the past
    $G restart    # a short training stopped and started again, across the change to long blocks, against one that never stopped
    $G price      # seconds per update and memory at both lengths, with the eye taught at every update: a ceiling, not a forecast
"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

from base import D, FAST, HERE, M, ROOT, TR, configuration, install, provenance, torch

P, NOTE = 8, HERE / "card.json"
PILOT = ROOT / "artifacts/saccade_asking_maze/p1_world1/ckpt_04.pt"      # the pilot's agent at two fifths: only its weights, to have gates that are open


def note(name, what):
    got = json.loads(NOTE.read_text()) if NOTE.exists() else {}
    got[name] = what
    NOTE.write_text(json.dumps(got, indent=1) + "\n")
    print(name, json.dumps(what)[:600], flush=True)


def lend(m, path=PILOT):
    """The pilot's weights in AP1.6's agent, every round with its only one's; the new field's own stay as they began. For checks alone. -> the names of what it couldn't fill."""
    old, new, missing = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"], m.state_dict(), []
    for k, v in new.items():
        part = k.split(".")
        if part[:2] == ["belief", "recollection"] and part[2] in ("question", "read"):
            part.pop(3)                                                  # the round
        o = old.get(".".join(part))
        if o is not None and k.startswith("belief.recollection.view."):  # what each round reads of a moment
            o = o.repeat(len(v) // len(o), *[1] * (o.ndim - 1))
        if o is None:
            missing.append(k)
        elif o.shape == v.shape:
            v.copy_(o)
        else:                                                            # what Mamba reads of a moment: the last field is another one
            assert k == "belief.recollection.view.weight", (k, o.shape, v.shape)
            known = v.shape[1] - m.denoiser.place.fields.moments["executed"]
            v[:, :known].copy_(o[:, :known])
    m.load_state_dict(new)
    return missing


def agree():
    cfg, dev = configuration(), torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.82)
    TR.pin_kernels()
    torch.manual_seed(1)
    m = M.M0(cfg)
    missing = lend(m)
    assert all("executed" in k for k in missing), missing
    m = m.to(dev).train()
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    start_weights = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    data = D.Streams(D.load_split(cfg)["train"][:64], 2, P, 1, None).next(256)
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-12))

    def once(n, mode, other_future=False):
        m.load_state_dict(start_weights), m.zero_grad(set_to_none=True)
        d, t = {k: v[:, :n + P].copy() for k, v in data.items()}, P + n // 2
        if other_future:                                                 # from this frame on the first stream acts, sees, earns and goes otherwise
            d["action"][0, t:] = (d["action"][0, t:] + 1) % cfg["data"]["actions"]
            d["prev_action"][0, t + 1:] = d["action"][0, t:-1]
            d["reward"][0, t + 1:] += 1
            d["frames"][0, t + 1:] = 255 - d["frames"][0, t + 1:]
            for k in ("position", "felt"):
                d[k][0, t + 1:] = d[k][1, t + 1:]
        f, out, aside = m.denoiser.place.fields, [], []
        f.watching, seen = True, f.mean_look.clone()
        hook = m.denoiser.register_forward_hook(lambda _, a, y: out.append(torch.cat([v.detach().float().cpu().flatten(2) for v in y], -1)))
        torch.manual_seed(443)
        with install(mode):
            terms, *_ = TR.p1_losses(m, d, m.belief.initial(2, dev), torch.zeros(2, P + 1, 256, device=dev), cfg, np.zeros(2, bool), 0, m.record.zero(2, dev), m.denoiser.place.store(2, n + P, dev, blank=P), aside=aside)
            loss = m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"] + terms["distance"]
            loss.backward()
        hook.remove()
        assert torch.equal(f.mean_look, seen)                            # how codes are spread waits for the end of the update
        f.publish()
        grads = {k: p.grad.flatten().float().cpu() for k, p in m.named_parameters() if p.grad is not None}
        return dict(y=out[0], b=aside[0]["before"].cpu(), g=torch.cat(list(grads.values())), rounds=[float(torch.cat([v for k, v in grads.items() if k.startswith(f"belief.recollection.{part}.{i}.")]).norm())
                    for part in ("question", "read") for i in range(3)], loss=float(loss.detach()))
    got = {}
    for n, plain in ((64, "base"), (256, "refresh")):
        torch.cuda.reset_peak_memory_stats()
        a, b, c = once(n, plain), once(n, FAST), once(n, FAST, True)
        same = n // 2 + 1                                                # new frames that come before the other future
        got[n] = dict(outputs=rel(b["y"], a["y"]), gradients=rel(b["g"], a["g"]), loss=[a["loss"], b["loss"]], past_moved=[float((b["y"][:, :same + P] - c["y"][:, :same + P]).abs().max()), float((b["b"][:, :same] - c["b"][:, :same]).abs().max())],
                      future_moved=rel(c["y"][:, same + P:], b["y"][:, same + P:]), rounds=b["rounds"], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        note(f"agree_{n}", got[n])
        g = got[n]                                                       # the bounds of Codex's check
        assert g["outputs"] < .012 and g["gradients"] < .08 and abs(a["loss"] - b["loss"]) < .005 * max(1, abs(a["loss"])) and max(g["past_moved"]) < 5e-5 and g["future_moved"] > .05 and min(g["rounds"]) > 0


def short(folder, until):
    """The real trainer on a schedule of five updates: a checkpoint after the fourth, then one long block; the eye put in use by force, for its costly path. Nothing of this is in run.py."""
    from resume import fingerprint
    from variants import replacement
    cfg = configuration()
    cfg["p1"].update(frames=8192, checkpoint_every_fraction=.5)
    cfg["optimizer"]["warmup_frames"], cfg["shortcut"]["bootstrap_start"] = 2048, 3
    cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 2048)
    cfg["fixation"]["predictive_eye"].update(label_after_frames=0, label_interval=2048, bootstrap_sites=32, bootstrap_steps=12)

    def in_use(self, model, eps, frames):
        self.published.load_state_dict(self.candidate.state_dict())
        self.served_version = self.version
        self.mixture.fill_(self.settings["learned_share"])
    TR.Controller.release, TR.monitor = in_use, lambda *a, **k: {"g1": 0.}
    provenance()
    torch.cuda.set_per_process_memory_fraction(.868)

    def same(now):
        kept = torch.load(folder / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
        got = {k: fingerprint(now[k]) == fingerprint(kept[k]) for k in ("model", "opt", "carry", "record", "streams", "cache", "place", "state", "fixation_controller", "rng")}
        (folder / "restored.json").write_text(json.dumps(got))
        assert all(got.values()), got
    import inspect
    line = next(l for l in inspect.getsource(TR.p1).splitlines() if l.startswith('    t0, u0 = time.time(), st["update"]'))
    train = replacement(TR.p1, [(line, "    if latest.exists(): same(snapshot())\n" + line)], same=same)
    with install(FAST):
        train(cfg, 1, folder, updates=until, log_every=1)
    last, stage = (torch.load(folder / n, map_location="cpu", mmap=True, weights_only=False) for n in ("latest.pt", "ckpt_01.pt"))
    assert "motor" not in last and "opt" in last and stage["evaluation_only"] and "opt" not in stage
    assert until < 5 or (folder / "latest.pt").samefile(folder / "ckpt_02.pt")


def restart():
    from resume import fingerprint
    ends, logs = [], []
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ap16-") as root:
        for branch, stops in (("stopped", (4, 5)), ("whole", (5,))):
            folder = Path(root) / branch
            for n in stops:
                subprocess.run([sys.executable, "-u", __file__, "short", str(folder), str(n)], check=True, cwd=ROOT)
            rows = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
            assert [r["steps"] for r in rows if "steps" in r] == [64] * 4 + [256]
            logs.append(next(r for r in rows if r.get("steps") == 256))
            ck = torch.load(folder / "latest.pt", map_location="cpu", mmap=True, weights_only=False)
            ends.append({k: fingerprint(ck[k]) for k in ("rng", "state", "streams")})
        restored = json.loads((Path(root) / "stopped" / "restored.json").read_text())
    off = {k: abs(logs[0][k] - logs[1][k]) / max(abs(logs[1][k]), 1e-8) for k in ("g1", "movement", "distance", "reward", "cont", "grad_norm", "tsp")}
    note("restart", dict(restored=restored, off=off, same_games=ends[0] == ends[1], peak_gib=max(r["peak_gib"] for r in logs)))
    assert all(restored.values()) and ends[0] == ends[1] and max(off.values()) < .01


def price():
    for length, n in ((64, 28), (256, 9)):
        cfg = configuration()
        cfg["shortcut"]["bootstrap_start"], cfg["memory"]["asking"]["late"] = 0, dict.fromkeys(cfg["memory"]["asking"]["late"], 0)
        cfg["fixation"]["predictive_eye"].update(label_after_frames=0, label_interval=16 * length, bootstrap_sites=32, bootstrap_steps=24)
        learn = TR.Controller.learn

        def at_once(self, observed):
            learn(self, observed)
            if self.initialized and not self.served_version:
                self.published.load_state_dict(self.candidate.state_dict())
                self.served_version = self.version
                self.mixture.fill_(self.settings["learned_share"])
        TR.Controller.learn = at_once
        torch.cuda.set_per_process_memory_fraction(.868)
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="ap16-") as folder, install(FAST):
            TR.p1(cfg, 1, Path(folder), updates=n, log_every=1, steps=length, checkpoints=False)
            rows = [json.loads(l) for l in (Path(folder) / "log.jsonl").read_text().splitlines()]
        TR.Controller.learn = learn
        note(f"price_{length}", dict(seconds=float(np.median([r["sec_per_update"] for r in rows[4:]])), peak_gib=max(r["peak_gib"] for r in rows), updates=n))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    short(Path(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "short" else {"agree": agree, "restart": restart, "price": price}[sys.argv[1]]()

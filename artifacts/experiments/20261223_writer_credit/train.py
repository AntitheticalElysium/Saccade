"""AP1.5 continued from its last checkpoint, its memory's learning rate raised, with far credit or without (PLAN.md, 3). Everything else is the trainer's own
(saccade/train.py): streams, looks of the served eye, losses, optimizer and its moments. Both arms draw the same data and the same noise.
    python train.py far|near [UPDATES]        # from the repository root, GPU -> OUT/ARM/{run.json, log.jsonl, ckpt_K.pt}; UPDATES: a rehearsal, no checkpoint
A finished run of exactly this code, recipe, start and corpus is kept; anything else in its place stops the launch. A broken run starts again from zero."""
import hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T
from saccade.predictive_eye import Controller

from credit import Past

HERE, OUT, dev = Path(__file__).parent, Path.home() / ".cache/saccade_runs/20261223_writer_credit", torch.device("cuda")
R = yaml.safe_load((HERE / "config.yaml").read_text())


def main():
    arm, stop = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None
    assert arm in ("far", "near")
    out = OUT / (arm if stop is None else f"rehearsal-{arm}")
    ck = torch.load(R["start"], map_location="cpu", mmap=True, weights_only=False)
    cfg, seed, kernels = ck["cfg"], ck["world_seed"], T.pin_kernels()
    world = {**T.run_provenance(cfg), "kernels": kernels}
    T.validate_resume(ck, T.load_cfg(), seed, world)                     # AP1.5's own configuration, code, inputs and corpora
    who = {"arm": arm, "updates": stop, "recipe": R, "start": T.file_sha256(R["start"]), "code": {f: T.file_sha256(HERE / f) for f in ("train.py", "credit.py", "config.yaml")}, "world": {k: v for k, v in world.items() if k != "git_commit"}}
    who["id"] = hashlib.sha256(json.dumps(who, sort_keys=True, default=str).encode()).hexdigest()
    if out.exists():
        same = (out / "run.json").exists() and json.loads((out / "run.json").read_text())["id"] == who["id"]
        if same and (out / f"ckpt_{R['checkpoints']:02d}.pt").exists():
            return print(arm, "is already trained", who["id"][:12])
        raise SystemExit(f"{out} holds another run, or a broken one: move it away by hand")
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({**who, "git_commit": world["git_commit"]}, indent=1, default=str) + "\n")
    d, P, S, n = cfg["data"], cfg["data"]["context_prefix"], cfg["data"]["chunk_steps"][1], cfg["data"]["streams"]
    model = M.M0(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.denoiser.checkpoint, memory = cfg["p1"]["activation_checkpointing"], model.belief.association
    eps = D.load_split(cfg)["train"]
    streams = D.Streams(eps, n, P, seed=seed, sensor=cfg["memory"]["sensor"], corpora=d["corpora"])
    streams.load_state(ck["streams"])
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    opt.load_state_dict(ck["opt"])                                       # its groups and moments; then the weights taught faster in groups of their own
    own = {id(p) for n, p in memory.named_parameters() if n.startswith(tuple(R["high"]))}
    for g in list(opt.param_groups):
        part = [p for p in g["params"] if id(p) in own]
        if part:
            g["params"] = [p for p in g["params"] if id(p) not in own]
            opt.add_param_group({**{k: v for k, v in g.items() if k != "params"}, "params": part, "memory": True})
    eye = Controller(model, cfg, out, dev, seed)                         # the served head keeps choosing the looks; no teaching of its successor,
    eye.load_state({**ck["fixation_controller"], "trace_rows": 0, "log_bytes": 0})   # which never touches the world's weights
    eye.settings["label_after_frames"] = 1 << 60
    carry = tuple(type(c)(*(getattr(c, f.name).to(dev) for f in M.fields(c))) for c in ck["carry"])
    cache, record, start = ck["cache"].to(dev), ck["record"].to(dev), dict(ck["state"])
    longest = max(sum(eps[i].T + 1 for i in w) for w in D.worlds(eps))
    place = model.denoiser.place.store(n, longest + P + S, dev, blank=P)
    place.load(ck["place"])
    torch.set_rng_state(ck["rng"]["cpu"].cpu()), torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
    del ck
    began = {n: p.detach().clone() for n, p in memory.named_parameters()}
    past, seen = Past(n, longest + S, cfg["belief"]["width"], memory.lag, dev), []
    memory.register_forward_pre_hook(lambda m, x: seen.append(x[0].detach()))
    log, frames, update, saved, tic = (out / "log.jsonl").open("w"), 0, 0, 0, time.time()
    while frames < R["frames"] and update != stop:
        chunk = streams.next(S)
        place.room(S, P)
        eye.prepare(chunk, streams, carry, cache, record, start["frames"] + frames, start["update"] + update)
        r = R["memory_lr"] * (o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * frames / R["frames"])))
        for g in opt.param_groups:
            g["lr"] = r if g.get("memory") else o["lr"] * g["lr_scale"] * o["min_lr_ratio"]   # the others: where AP1.5's schedule ended
        opt.zero_grad(set_to_none=True)
        first = torch.as_tensor(chunk["first"][:, P:], device=dev)
        fresh = first & torch.as_tensor(chunk["world"][:, P:] != chunk["world"][:, P - 1:-1], device=dev)
        boot, logs, sent = T.bootstrap_rows(cfg, seed, start["update"] + update), [], torch.zeros_like(memory.value[1].weight)
        for rows in np.array_split(np.arange(n), d["accumulate_at_256"]):
            now, held = M.carry_rows(carry, rows), ("base", "pending", "key")
            for f in held if arm == "far" else ():
                getattr(now[-1], f).requires_grad_()                     # the table at the chunk's start: its gradient is the past's lesson
            seen.clear()
            terms, after, cache[rows], record[rows] = T.p1_losses(model, D.select(chunk, rows), now, cache[rows], cfg, boot[rows], start["update"] + update, record[rows],
                                                                  place.lanes(slice(rows[0], rows[-1] + 1)))
            ((model.harmoniser(T.groups(terms)) + terms["noise"] + terms["movement"]) / d["accumulate_at_256"]).backward()
            if arm == "far":
                before = memory.value[1].weight.grad.clone()
                past.teach(rows.tolist(), memory, *(getattr(now[-1], f).grad for f in held))
                sent += memory.value[1].weight.grad - before
                past.add(rows.tolist(), seen[0], first[rows], fresh[rows], memory, update)
            M.carry_put(carry, rows, after)
            logs.append({k: float(v.detach()) for k, v in terms.items()})
        del terms, after, now
        place.t += S
        writer = memory.value[1].weight.grad
        far = {"writer_gradient": float(writer.norm()), "of_it_from_the_past": float(sent.norm()), "agreement": float(torch.cosine_similarity((writer - sent).flatten(), sent.flatten(), 0))}
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"], error_if_nonfinite=True))
        observed = int(chunk["valid"][:, P:].sum())
        eye.learn(observed)
        opt.step()
        frames, update = frames + observed, update + 1
        moved = {q: float(torch.cat([(p.detach() - began[n]).flatten() for n, p in memory.named_parameters() if n.startswith(q)]).norm() / torch.cat([z.flatten() for n, z in began.items() if n.startswith(q)]).norm())
                 for q in ("key", "value", "query", "read")}
        row = {"update": update, "frames": frames, "memory_lr": r, "grad_norm": gn, **far, "moved": moved, "loss": float(sum(np.mean([l[k] for l in logs]) for k in ("g1", "reward", "cont", "reward_forecast", "cont_forecast"))), **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},
               "seconds": round(time.time() - tic, 1), "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
        log.write(json.dumps(row) + "\n"), log.flush()
        if update % 25 == 0 or stop:
            print(json.dumps(row), flush=True)
        if stop is None and frames >= (saved + 1) * R["frames"] / R["checkpoints"]:
            saved += 1
            T.atomic_checkpoint({"model": model.state_dict(), "cfg": cfg, "world_seed": seed, "state": {"frames": frames, "update": update}, "run": who["id"]}, out / f"ckpt_{saved:02d}.pt")


if __name__ == "__main__":
    main()

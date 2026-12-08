"""Fit matched current/causal readers on TRAIN and test fixed DEV controls and saved dreams."""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from saccade import data as D

from .temporal import Adapter, HISTORY, REFIT, RUN, history_windows, mapped

R = REFIT
G = R.GHOST
P = R.P


def windows(episodes, count, seed, excluded=()):
    rng = np.random.default_rng(seed)
    legal = [i for i, e in enumerate(episodes) if e.T >= 100 and e.key not in excluded]
    for i in rng.permutation(legal)[:count]:
        e = episodes[i]
        t = D.episode_fields(e)["game_state"].numpy()
        changes = np.flatnonzero(t[1:] != t[:-1]) + 1
        active = np.flatnonzero(t == 0)
        centers = [int(rng.choice(active if len(active) else np.arange(len(t))))]
        centers.extend(int(rng.choice(m)) for state in sorted(set(t[changes]))
                       if len(m := changes[t[changes] == state]))
        for center in centers:
            start, end = max(0, center - 14), min(e.T, center + 19)
            yield i, start, end


@torch.inference_mode()
def clips(encoder, episodes, where):
    for i, a, b in where:
        episode = episodes[i]
        fields = D.episode_fields(episode)
        frames = D.frames_of(episode, a, b)
        p = encoder.periphery(torch.from_numpy(frames))[0].float()
        sprites = [P.PIXELS.sprites(frame) for frame in frames]
        absent = (np.nan, np.nan)
        points = np.asarray([[row[n][:2] if row[n] is not None else absent
                              for n in ("pacman", *G.NAMES)] for row in sprites], np.float32)
        afraid = [list(row["scared"][:4]) for row in sprites]
        scared = np.asarray([[v[:2] for v in s] + [absent] * (4 - len(s)) for s in afraid], np.float32)
        yield dict(p=p, points=points, scared=scared, phase=fields["game_state"][a:b+1].long(),
                   lives=fields["lives"][a:b+1].long(), clip=(episode.key, a, b))


def materialize(encoder, episodes, count, seed, excluded=()):
    # Ordinary tensors are required for backward through the frozen heads.
    result = []
    for row in clips(encoder, episodes, windows(episodes, count, seed, excluded)):
        result.append({k: v.clone() if torch.is_tensor(v) else v for k, v in row.items()})
    return result


def losses(reader, adapter, x, row):
    z = adapter(x)
    player_class, player_offset, present = row[0:3]
    logits, offsets = reader.player(z)
    chosen = offsets[torch.arange(len(z)), player_class.clamp(max=80)]
    player_loss = F.cross_entropy(logits, player_class) + 10 * ((chosen - player_offset).square().sum(-1) * present).mean()
    ghost_loss = G.loss(reader.ghosts, z, *row[3:7])
    phase, lives = reader.heads.status(z.flatten(1)).split((6, 8), -1)
    return player_loss + ghost_loss + F.cross_entropy(phase, row[7]) + .5 * F.cross_entropy(lives, row[8])


def corruption(x, scale, gen, strong=False):
    # Train on factual targets, with transient spatial corruption independent of actors and phase.
    b, h, cells, dim = x.shape
    strength = .75 if strong else .45
    noisy = x + strength * scale * torch.randn((b, h, cells, dim), generator=gen)
    drop = (torch.rand((b, h, cells, 1), generator=gen) < .12)
    corrupted = torch.where(drop, noisy.mean(2, keepdim=True), noisy)
    take = torch.rand((b, 1, 1, 1), generator=gen) < (.85 if strong else .65)
    return torch.where(take, corrupted, x)


def fit(reader, examples, steps):
    z = torch.cat([history_windows(mapped(reader, r["p"])) for r in examples])
    xy = np.concatenate([q["points"] for q in examples])
    scared = np.concatenate([q["scared"] for q in examples])
    y = (*R.TRACK.target(torch.from_numpy(xy[:, 0])), *G.targets(xy[:, 1:], scared),
         *(torch.cat([r[key] for r in examples]) for key in ("phase", "lives")))
    scale = z[:, -1].reshape(-1, 16).std(0).clamp_min(.003)
    output = {}
    for name in ("frame", "causal"):
        torch.manual_seed(71701)
        gen = torch.Generator().manual_seed(7125)
        adapter = Adapter()
        adapter.scale.copy_(scale)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=8e-4, weight_decay=.01)
        for step in range(steps):
            idx = torch.randint(len(z), (24,), generator=gen)
            x = corruption(z[idx], scale, gen)
            if name == "frame":
                x = x[:, -1:].expand(-1, HISTORY, -1, -1)
            loss = losses(reader, adapter, x, [a[idx] for a in y])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.)
            optimizer.step()
            if (step + 1) % 100 == 0:
                print(name, step + 1, round(float(loss.detach()), 4), flush=True)
        output[name] = adapter.eval().requires_grad_(False)
    return output


def predicts(reader, adapter, name, h):
    if name == "raw":
        z = h[:, -1]
    else:
        if name in ("frame", "causal_no_past"):
            h = h[:, -1:].expand(-1, HISTORY, -1, -1)
        z = adapter(h)
    return [r for x in z.split(48) for r in super(R.RefitReader, reader).read(x)]


def score(truth, guessed, out):
    def point(x):
        return (np.nan, np.nan) if x is None else x

    pred = np.asarray([[point(row["pac"]), *(point(g) for g in row["ghosts"])] for row in guessed])
    actual = truth["points"]
    present, visible = np.isfinite(actual[..., 0]), np.isfinite(pred[..., 0])
    delta = pred - actual
    delta[..., 0] = (delta[..., 0] + 112) % 224 - 112
    aligned = present & (np.linalg.norm(delta, axis=-1) <= 8)
    phase = np.asarray([r["phase"] for r in guessed])
    factual = np.asarray(truth["phase"])
    active = factual == 0
    changes = (factual[1:] != factual[:-1])
    prior = lambda x: x[1:] & x[:-1]
    toggles = (visible[1:] != visible[:-1]) & prior(present) & prior(active)[:, None]
    add = dict(frames=len(pred), phase_correct=(phase == factual).sum(),
               active=active.sum(), false_non_play=(active & (phase != 0)).sum(),
               phase_changes=changes.sum(), correct_new_phase=(changes & (phase[1:] == factual[1:])).sum(),
               standby=(factual == 1).sum(), correct_standby=((factual == 1) & (phase == 1)).sum(),
               fear_targets=np.isfinite(truth["scared"][..., 0]).sum(),
               fear_count_wrong=sum(len(r["frightened"]) != np.isfinite(s[:, 0]).sum()
                                    for r, s in zip(guessed, truth["scared"])))
    for name, sl in (("pac", slice(0, 1)), ("ghost", slice(1, 5))):
        for key, arr in (("targets", present), ("miss", present & ~visible), ("false", ~present & visible),
                         ("within8", aligned), ("active_toggles", toggles)):
            add[f"{name}_{key}"] = arr[:, sl].sum()
        add[f"{name}_aligned_active"] = (aligned[:, sl] & active[:, None]).sum()
    for k, v in add.items():
        out[k] = out.get(k, 0) + int(v)


@torch.inference_mode()
def evaluate(reader, adapters, cases, dream=False):
    modes = ("raw", "frame", "causal", "causal_no_past")
    result = {test: {m: {} for m in modes} for test in (("dream",) if dream else ("clean", "corrupted"))}
    scale = adapters["causal"].scale
    gen = torch.Generator().manual_seed(60315)
    per_clip = {}
    for case in cases:
        h = history_windows(mapped(reader, case["p"]))
        if dream and "initial" in case:
            h = history_windows(mapped(reader, torch.cat([case["initial"][None], case["p"]])))[1:]
        for test, target in result.items():
            if test == "corrupted":
                seq = corruption(mapped(reader, case["p"])[None], scale, gen, strong=True)[0]
                h = history_windows(seq)
            for mode in modes:
                a = adapters.get("causal" if mode == "causal_no_past" else mode)
                expected = predicts(reader, a, mode, h)
                score(case, expected, target[mode])
                if dream:
                    part = per_clip.setdefault(str(case["clip"]), {}).setdefault(mode, {})
                    score(case, expected, part)
    return result, per_clip


def saved_dreams(base, mode, episodes):
    storage = R.HERE / "run" / base
    report = json.loads((storage / (mode + ".json")).read_text())
    for j, r in enumerate(report["rows"]):
        i, p, n = r["index"], r["prefix"], r["frames"]
        episodes_i = episodes[i]
        fields = D.episode_fields(episodes_i)
        truth = D.frames_of(episodes_i, p, p+n-1)
        sprites = [P.PIXELS.sprites(rgb) for rgb in truth]
        absent = (np.nan, np.nan)
        xy = [[s[k][:2] if s[k] is not None else absent for k in ("pacman", *G.NAMES)] for s in sprites]
        scared = [[v[:2] for v in s["scared"][:4]] + [absent] * (4 - len(s["scared"][:4])) for s in sprites]
        with np.load(storage / f"{mode}-{j}.npz") as tape:
            yield dict(p=torch.from_numpy(tape["periphery"]), initial=torch.from_numpy(tape["initial"]),
                       clip=(j, r["episode"]), points=np.asarray(xy), scared=np.asarray(scared),
                       phase=fields["game_state"][p:p+n], lives=fields["lives"][p:p+n])


def main():
    from .play import load_reader
    import importlib
    cps = importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.replay").CPS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", choices=cps, default="step2500")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--train-games", type=int, default=72)
    ap.add_argument("--dev-games", type=int, default=22)
    args = ap.parse_args()
    torch.set_num_threads(2)
    base = args.label
    chk = cps[base]
    reader = load_reader(R.HERE / "run" / base / "reader.pt")
    enc, cfg = R.frozen_encoder(chk)
    splits = D.load_split(cfg)
    held = {r["episode"] for r in json.loads((R.HERE / "run" / base / "uniform.json").read_text())["rows"]}
    train = materialize(enc, splits["train"], args.train_games, 19139)
    print("train clips/frames", len(train), sum(len(q["p"]) for q in train), flush=True)
    val = materialize(enc, splits["dev"], args.dev_games, 25847, held)
    print("dev clips/frames", len(val), sum(len(q["p"]) for q in val), flush=True)
    adapters = fit(reader, train, args.steps)
    report, _ = evaluate(reader, adapters, val)
    report.update(train_clips=[c["clip"] for c in train], dev_clips=[c["clip"] for c in val],
                  world_sha256=reader.world_sha256, steps=args.steps)
    for mode in ("uniform", "eye20") if base == "step2500" else ("uniform",):
        scores, detail = evaluate(reader, adapters, saved_dreams(base, mode, splits["dev"]), dream=True)
        report[mode] = scores["dream"]
        report[mode + "_clips"] = detail
    (RUN / f"{base}-readers.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, adapter in adapters.items():
        torch.save(dict(world_sha256=reader.world_sha256, reader_sha256=reader.bundle_sha256,
                        frames=HISTORY if name == "causal" else 1, adapter=adapter.state_dict()),
                   RUN / f"{base}-{name}.pt")
    print({k: v for k, v in report.items() if k in ("clean", "corrupted", "uniform", "eye20")}, flush=True)


if __name__ == "__main__":
    main()

"""CPU terminal audit with paired fixation draws and independently acquired histories."""
import argparse
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, train as T

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.session")
Q = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.eye_qualification")
META = importlib.import_module("artifacts.experiments.20261207_ap1p4_review.contracts")
OLD = EXP / "20261207_ap1p4_finetune/run/world/ckpt_52.pt"
NEW = EXP / "20261207_ap1p4_finetune/run/full/ckpt_27.pt"
CPU = torch.device("cpu")
WARM, ACQUIRE = 96, 24
REPEATS = 2


@dataclass
class Root:
    split: str
    index: int
    tick: int
    live_panel: bool


def exact_panel(episodes, cfg):
    by_key = {r["key"]: r for r in map(json.loads, (META.PRODUCTION / "monitor_episodes.jsonl").read_text().splitlines())}
    rows = [dict(by_key[e.key], T=e.T, reward=np.r_[0, D.episode_fields(e)["rewards"].numpy()]) for e in episodes]
    prefix = cfg["data"]["context_prefix"]
    streams = D.Streams(episodes, cfg["data"]["streams"], prefix, Q.SEED, D.frame_offsets(episodes))
    found = []
    with patch.object(D, "gather", lambda _eps, recs, off, sensor: META.gather_metadata(rows, recs, off, sensor)):
        for _ in range(Q.CHUNKS):
            chunk = streams.next(64)
            for i, tick, valid in zip(*(chunk[k][:, prefix:].reshape(-1) for k in ("episode_index", "ts", "valid"))):
                if valid and tick and D.episode_fields(episodes[i])["terminated"][tick-1]:
                    found.append((int(i), int(tick)))
    return found


def terminal_sites(eps, limit, rng):
    roots = []
    tally = dict(games=len(eps), terminals=0, term_phase4=0, early=0)
    for i in rng.permutation(len(eps)):
        i = int(i)
        e = eps[i]
        fields = D.episode_fields(e)
        terms = np.flatnonzero(fields["terminated"].numpy()) + 1
        if terms.size:
            tally["terminals"] += len(terms)
            tally["term_phase4"] += sum(int(fields["game_state"][x]) == 4 for x in terms)
            eligible = [int(t) for t in terms if t >= WARM + ACQUIRE and int(fields["game_state"][t]) == 4]
            tally["early"] += int((terms < WARM + ACQUIRE).sum())
            if eligible and len(roots) < limit:
                roots.append((i, eligible[-1]))
    return roots, tally


def read_sources(cfg, maximum):
    split = D.load_split(cfg)
    actual = exact_panel(split["monitor"], cfg)
    mon, mon_tally = terminal_sites(split["monitor"], 32, np.random.default_rng(62124))
    dev, dev_tally = terminal_sites(split["dev"], maximum, np.random.default_rng(62125))
    roots = [Root("monitor", i, t, (i, t) in actual) for i, t in mon]
    roots.extend(Root("dev", i, t, False) for i, t in dev)
    got = [[split["monitor"][i].key, t, int(D.episode_fields(split["monitor"][i])["game_state"][t])] for i, t in actual]
    print("Live qualification terminal roots", got, "monitor", mon_tally, "dev", dev_tally, flush=True)
    return split, roots, dict(live_terminal_roots=got, monitor=mon_tally, dev=dev_tally)


def head_from(ck, world):
    s = ck["fixation_controller"]
    h = GR.Head(2 * world.denoiser.W).eval().requires_grad_(False)
    h.load_state_dict(s["candidate"])
    return h, s["mean"], s["std"], s["settings"]["temperature"]


@torch.inference_mode()
def take_batch(world, cfg, split, roots, head, seed, target_shift, coupling, device=CPU, learned_fraction=.2):
    eps = [split[r.split][r.index] for r in roots]
    length = WARM + ACQUIRE + 1
    rng = np.random.default_rng(seed)
    base = rng.integers(1, M.GRID - 1, size=(len(roots), length, 2))
    recs = [[(i, i+1, t, *fix) for t, fix in zip(range(r.tick + target_shift - length + 1, r.tick + target_shift + 1), base[i])]
            for i, r in enumerate(roots)]
    data = T.tensors(D.gather(eps, recs), device)
    frames, fix = data["frames"], data["fixation"]
    # The repeated arms share encoded periphery, factual action/outcome, and context noise.
    if device.type == "cuda":
        parts = [world.perception.periphery(q) for q in frames.flatten(0, 1).split(16)]
        p, v = (torch.cat(q).unflatten(0, frames.shape[:2]) for q in zip(*parts))
    else:
        p, v = world.perception.periphery(frames)
    base_crops = M.crop(frames[:, :WARM], fix[:, :WARM]).flatten(0, 1)
    g = torch.cat([world.perception.sharp(x) for x in base_crops.split(24)]).unflatten(0, (len(eps), WARM))
    d = world.denoiser
    signal = cfg["edm"]["shortcut"]["context_signal"]
    tau = signal / d.k_max
    ctx_rng = torch.Generator(device=device).manual_seed(seed + 1)
    np_ = torch.randn(p.shape, device=device, generator=ctx_rng)
    nv = torch.randn(v.shape, device=device, generator=ctx_rng)
    pc, vc = p * tau + (1 - tau) * np_, v * tau + (1 - tau) * nv
    start = data["first"].clone()
    start[:, 0] = True
    zero = world.record.zero(len(eps), device)
    _, clean = world.record.scan(world.record.input(p), start, zero)
    reads, _ = world.record.scan(world.record.input(p + cfg["record"]["denoiser_noise"] * (np_ - p)), start, zero)
    obs = M.Percept(p[:, :WARM], g, v[:, :WARM], fix[:, :WARM])
    embed = world.belief.percept_embed(obs, clean[:, :WARM])
    acts = tuple(data[f][:, :WARM] for f in ("reward", "terminated", "action"))
    y, carry = world.belief(world.belief.tokens(embed, *acts), world.belief.initial(len(eps), device))
    pre = y[:, -1:]
    code = torch.full_like(data["prev_action"][:, WARM:-1], M.shortcut_code(signal, d.k_max.bit_length() - 1, d.k_max))
    centres, windows = C.CENTRES.to(device), C.WIN.to(device)
    seq = torch.arange(M.N, device=device)
    angle = torch.cat(((seq % M.GRID)[:, None] * d.f_space, (seq // M.GRID)[:, None] * d.f_space), -1)
    angle = torch.cat((angle, angle.new_zeros((1 + d.K, angle.shape[-1]))), 0)[None, None, None]
    rotary = angle.cos(), angle.sin()
    full = GR.physical_base(d, pc[:, WARM:-1], vc[:, WARM:-1], reads[:, WARM:-1], code,
                            data["prev_action"][:, WARM:-1])

    results = []
    for rep in range(REPEATS):
        gen = torch.Generator(device=device).manual_seed(seed + 11 + rep)
        u = torch.rand((len(eps), ACQUIRE), device=device, generator=gen, dtype=torch.float64)
        coin = torch.rand((len(eps), ACQUIRE), device=device, generator=gen, dtype=torch.float64)
        learned_draw = torch.rand((len(eps), ACQUIRE), device=device, generator=gen, dtype=torch.float64)
        choices = []
        logscore = []
        uniform_crops = []
        for fraction in (0., learned_fraction):
            state = M.carry_rows(carry, slice(None))
            belief = pre
            trace = []
            for j in range(ACQUIRE):
                t = WARM + j
                selection = (49 * u[:, j]).long().clamp_max(48)
                if fraction and coupling == "inverse":
                    tokens = GR.current_tokens(d, tuple(x[:, j:j+1] for x in full), world.belief.memory(belief), rotary)
                    with torch.autocast(device.type, enabled=False):
                        prob = GR.probabilities(head[0], GR.take_windows(tokens, windows), *head[1:],
                                                torch.tensor(fraction, device=device))
                    selection = torch.searchsorted(prob.double().cumsum(-1), u[:, j:j+1].contiguous()).squeeze(-1).clamp_max(48)
                elif fraction:
                    active = coin[:, j] < fraction
                    if active.any():
                        tokens = GR.current_tokens(d, tuple(x[active, j:j+1] for x in full),
                                                   world.belief.memory(belief[active]), rotary)
                        with torch.autocast(device.type, enabled=False):
                            prob = GR.probabilities(head[0], GR.take_windows(tokens, windows), *head[1:],
                                                    torch.ones((), device=device))
                        draw = learned_draw[active, j:j+1].contiguous()
                        selection[active] = torch.searchsorted(prob.double().cumsum(-1), draw).squeeze(-1).clamp_max(48)
                focus = centres[selection]
                if fraction and coupling == "mixture":
                    g = uniform_crops[j].clone()
                    changed = selection != choices[0][j]
                    if changed.any():
                        g[changed] = world.perception.sharp(M.crop(frames[changed, t], focus[changed]))[:, None]
                else:
                    g = world.perception.sharp(M.crop(frames[:, t], focus))[:, None]
                    if not fraction and coupling == "mixture":
                        uniform_crops.append(g)
                current = M.Percept(p[:, t:t+1], g, v[:, t:t+1], focus[:, None])
                e = world.belief.percept_embed(current, clean[:, t:t+1])
                tokens = world.belief.tokens(e, *(data[f][:, t:t+1] for f in ("reward", "terminated", "action")))
                y, state = world.belief(tokens, state)
                belief = y[:, -1:]
                trace.append(selection)
            if target_shift == 0:
                assert data["terminated"][:, -1].all()
            else:
                assert not data["terminated"][:, -1].any()
            forecast = world.outcome.features(belief[:, 0], None)
            logit = world.outcome.cont_logit(forecast, data["reward"][:, -1]).float()
            logscore.append((F.logsigmoid(-logit if target_shift == 0 else logit).cpu().numpy(),
                             logit.neg().sigmoid().cpu().numpy()))
            choices.append(torch.stack(trace))
        results.append(dict(delta=(logscore[1][0] - logscore[0][0]).tolist(),
                            base_p=logscore[0][1].tolist(), eye_p=logscore[1][1].tolist(),
                            changed_looks=(choices[0] != choices[1]).sum(0).tolist()))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=NEW)
    p.add_argument("--tag", default="step1000")
    p.add_argument("--dev", type=int, default=40)
    p.add_argument("--early", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--coupling", choices=("inverse", "mixture"), default="inverse")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    world, cfg = V4.load(args.checkpoint, CPU)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    head = head_from(ck, world)
    version = ck["fixation_controller"]["version"]
    del ck
    split, roots, metadata = read_sources(cfg, args.dev)
    shift = -4 if args.early else 0
    if args.early:
        roots = [r for r in roots if r.tick >= WARM + ACQUIRE - shift]
    report = dict(checkpoint_sha256=T.file_sha256(args.checkpoint), version=version, shift=shift,
                  coupling=args.coupling, metadata=metadata, rows=[])
    target = HERE / f"{args.tag}.json"
    if target.exists():
        previous = json.loads(target.read_text())
        assert {k: v for k, v in previous.items() if k != "rows"} == {k: v for k, v in report.items() if k != "rows"}
        for root, row in zip(roots, previous["rows"]):
            assert all(row[k] == v for k, v in vars(root).items())
        report["rows"] = previous["rows"]
        assert len(report["rows"]) <= len(roots) and len(report["rows"]) % 4 == 0
    for j in range(len(report["rows"]), len(roots), 4):
        picks = roots[j:j+4]
        outcomes = take_batch(world, cfg, split, picks, head, 44104 + j, shift, args.coupling)
        for k, r in enumerate(picks):
            row = dict(game=split[r.split][r.index].key, **vars(r),
                       result=[{f: values[k] for f, values in case.items()} for case in outcomes])
            report["rows"].append(row)
        print("scored", len(report["rows"]), "of", len(roots), flush=True)
        temporary = HERE / f"{args.tag}.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(target)


if __name__ == "__main__":
    main()

"""Paired visual worlds on the exact same endogenous motion and observation-control tape."""

import copy
import json
import sys
import time

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import DREAM, OFF, ORIG, OUT, P, seedof
from .live import World, gather, measured


class Archive:
    def __init__(self, xy, types):
        # Judge only. Absolutes and terrain never enter the movement or scene generators.
        self.observations = {}
        self.seen = {}
        self.offset = OFF
        for t, (pos, cells) in enumerate(zip(xy, types)):
            for loc, value in zip(pos + self.offset, cells):
                if np.all((loc >= 0) & (loc < 64)):
                    k = tuple(loc.tolist())
                    self.seen[k] = t
                    self.observations[k] = int(value)

    def score_at(self, pos, t):
        locations = pos + self.offset
        valid = ((locations >= 0) & (locations < 64)).all(1)
        keys = [tuple(loc.tolist()) for loc in locations]
        target = np.array([self.observations.get(k, -1) for k in keys])
        age = np.array([t - self.seen.get(k, t) for k in keys])
        mask = valid & (target >= 0) & (age > 8)
        for k, ok in zip(keys, valid):
            if ok:
                self.seen[k] = t
        return target, mask


def factual_rgb(fr):
    n = len(fr)
    return fr.reshape(n, 9, 7, 9, 7, 3).transpose(2, 3).reshape(n, 81, 147)[:, :63].float() / 127.5 - 1


def entities(split):
    labels = "train" if split == "monitor" else split
    with np.load(T.ROOT / T.load_cfg()["memory"]["sensor"] / f"s0_{labels}_labels.npz") as z:
        return {
            k: z[k] for k in ["s_" + m + "_" + v for m in ("zombies", "skeletons", "cows") for v in ("p", "m")]
        }


def mob_mask(pos, row, animals):
    n = len(pos)
    out = np.zeros((n, 63), bool)
    for m in ["zombies", "skeletons", "cows"]:
        pp = animals["s_" + m + "_p"][row].astype(int) - pos[:, None]
        r, c = pp[..., 0] + 3, pp[..., 1] + 4
        inside = animals["s_" + m + "_m"][row] & (r >= 0) & (r < 7) & (c >= 0) & (c < 9)
        lane, ix = np.nonzero(inside)
        out[lane, r[lane, ix] * 9 + c[lane, ix]] = True
    return out


@torch.no_grad()
def main(seed, panel, candidate, draws=2, other="none", slow=None):
    stem = f"dream_{seed}_{panel}_{candidate}_{other}" + (f"_slow_{slow}" if slow else "")
    if (OUT / f"{stem}.npz").exists():
        return
    torch.set_num_threads(2)
    parity = OUT / "batch_parity.json"
    if not parity.exists():
        from .pack_checks import main as check_batches

        try:
            check_batches()
        except (RuntimeError, AssertionError) as ex:
            parity.write_text(json.dumps({"unusable": str(ex)}) + "\n")
        torch.cuda.empty_cache()
    parity = json.loads(parity.read_text())
    from .packed import followers

    # Identical frozen parameters can share storage across readout variants.
    # Modules and cue hooks remain separate, as do every branch's recurrent
    # state and fast weights. Verify values before aliasing; no batching here.
    owners = {}

    def make_world(writer, kind):
        world = World(writer, seed, kind, slow)
        if writer not in owners:
            owners[writer] = world
            return world
        source = owners[writer]
        for dst, src in [
            (world.m, source.m),
            (world.motion, source.motion),
            (world.reader, source.reader),
            (world.eye.head, source.eye.head),
        ]:
            originals = dict(src.named_parameters())
            for name, param in dst.named_parameters():
                old = originals[name]
                assert not param.requires_grad or dst in (world.motion, world.reader, world.eye.head)
                if not torch.equal(param, old):
                    raise ValueError("Expected identical frozen weights: " + name)
                param.data = old.data
        return world

    worlds = {(w, k): make_world(w, k) for w in ("ridge", "mub_min") for k in (candidate, other)}
    if candidate in ("innovation", "centered", "visual") and panel in ("ordinary", "load") and slow is None:
        for control in ("rigid", "stationary"):
            worlds["ridge", control] = make_world("ridge", control)
    if candidate in ("innovation", "centered", "visual") and panel in ("ordinary", "replicate") and slow is None:
        for w in ("ridge", "mub_min"):
            worlds[w, "global"] = make_world(w, "global")
    if candidate in ("innovation", "centered", "visual") and slow is None:
        for companion in ("innovation", "centered", "visual"):
            if candidate != companion:
                for w in ("ridge", "mub_min"):
                    worlds[w, companion] = make_world(w, companion)
    wr = worlds["ridge", candidate]
    cfg = wr.cfg
    spec = json.load(open(ORIG / "panels.json"))["panels"][panel]
    split = spec["split"]
    items = spec["items"][:32] if panel == "ordinary" else spec["items"]
    items = sorted(items, key=lambda r: r["length"])
    eps = {e.key: e for e in D.load_split(cfg)[split]}
    absolute, tiles, offset = P.raw_labels(split)
    animals = entities(split)
    H = 32
    data = {}
    example = {}
    example_ep = None
    if panel == "replicate" and seed == 73034 and slow is None:
        forks = json.load(open(OUT / "engine_forks.json"))
        example_ep = next(
            (
                r["episode"]
                for r in forks
                if r["panel"] == panel and r["valid"] >= 16 and r["different_pose"] >= 12
            ),
            None,
        )
    partdir = OUT / ".parts" / stem
    partdir.mkdir(parents=True, exist_ok=True)

    def save(k, x):
        a = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        batch_rows.setdefault(k, []).append(a)

    for left in range(0, len(items), 4):
        part = partdir / f"{left:03}.npz"
        if part.exists():
            with np.load(part) as finished:
                for k in finished.files:
                    data.setdefault(k, []).append(finished[k])
            continue
        batch_rows = {}
        started = time.perf_counter()
        selected = items[left : left + 4]
        n = len(selected)
        games = [eps[r["key"]] for r in selected]
        warm = 128 if panel == "ordinary" else min(r["length"] for r in selected) - H
        c = gather(wr, games, [0] * n, warm + H, seedof(panel, left, "fix"))
        roots = np.array([offset[e.shard, e.slot] for e in games])
        origin = absolute[roots].astype(int)
        names = [e.key for e in games]
        known = [Archive(absolute[r : r + warm].astype(int), tiles[r : r + warm]) for r in roots]
        with T.autocast(wr.device, cfg):
            native = {}
            frozen_prefix = {}
            observed = {}
            for k, w in worlds.items():
                output_only = k[1] in ("innovation", "stationary", "rigid", "none", "centered", "visual")
                if output_only and k[0] in frozen_prefix:
                    native[k] = frozen_prefix[k[0]]
                else:
                    capture = k[0] not in observed
                    native[k] = w.prefix(c, warm, seedof(panel, left, "warm"), read_real=capture)
                    if capture:
                        observed[k[0]] = w.last_observed_types
                    if output_only:
                        frozen_prefix[k[0]] = native[k]
        trial_worlds = worlds.copy()
        if panel == "replicate" and slow is None:
            for w in ("ridge", "mub_min"):
                trial_worlds[w, "cleared"] = worlds[w, candidate]
                native[w, "cleared"] = native[w, candidate]
        reference_grids = {}
        for writer, predictions in observed.items():
            grid = np.full((n, 64, 64), -1, dtype=np.int16)
            for i, memory in enumerate(known):
                keys = np.asarray(list(memory.seen))
                times_seen = np.asarray(list(memory.seen.values()))
                rel = keys - absolute[roots[i] + times_seen].astype(int)
                cells = (rel[:, 0] + 3) * 9 + rel[:, 1] + 4
                grid[i, keys[:, 0], keys[:, 1]] = predictions[i, times_seen, cells]
            reference_grids[writer] = grid
        classes0 = {
            key: trial_worlds[key].reader(st.p[:, 0].float(), st.v[:, 0].float()) for key, st in native.items()
        }
        load = np.array([len(np.unique(absolute[r : r + warm - 4], axis=0)) for r in roots])
        # Both writer sources supply a tape. Each follower reuses the chosen gaze,
        # sampled outcomes and displacement as well as diffusion noise at every step.
        schedules = [("sample", driver, dr) for driver in ("ridge", "mub_min") for dr in range(draws)]
        schedules += [("native_sample", d, 0) for d in ("ridge", "mub_min")]
        schedules += [("record", d, 0) for d in ("ridge", "mub_min")]
        original_data = c
        if panel in ("load", "replicate") and slow is None:
            with np.load(OUT / f"engine_{panel}.npz") as file:
                oracle = {
                    key: np.stack([file[name + "_" + key] for name in names])
                    for key in ("pos", "frames", "action", "reward", "end", "mob", "view", "alive")
                }
            oracle_c = dict(c)
            for k in ("prev_action", "action", "reward", "terminated", "frames", "position"):
                oracle_c[k] = c[k].clone()
            for k, arr in [
                ("prev_action", oracle["action"]),
                ("reward", oracle["reward"]),
                ("terminated", oracle["end"]),
                ("frames", oracle["frames"]),
                ("position", oracle["pos"] - origin[:, None]),
            ]:
                oracle_c[k][:, warm:] = torch.as_tensor(arr, device="cuda")
            oracle_c["action"][:, warm:-1] = oracle_c["prev_action"][:, warm + 1 :]
            schedules += [("engine", driver, 0) for driver in ("ridge", "mub_min")]
        for policy, driver, dr in schedules:
            engine = policy == "engine"
            c = oracle_c if engine else original_data
            lead = (driver, other if policy == "native_sample" else candidate)
            order = [lead, *[k for k in trial_worlds if k != lead]]
            # Keep all primary branches on every tape. Ancillary readout and empty-bank
            # ablations take the first draw of each learned driver and one factual/oracle tape.
            controls = (policy == "sample" and dr == 0) or (policy in ("record", "engine") and driver == "ridge")
            run_order = [k for k in order if k[1] in (candidate, other) or controls]
            state = {k: native[k].fork() for k in run_order}
            previous_class = classes0.copy()
            for key, st in state.items():
                if key[1] == "cleared":
                    ww = trial_worlds[key]
                    st.bank = (M.PlaceStream if key[0] == "ridge" else DREAM.CodedStream)(
                        ww.den.place, n, ww.device
                    )
            memory = [copy.copy(k) for k in known]
            for m in memory:
                m.seen = m.seen.copy()
            cumulative = torch.zeros_like(state[lead].xy)
            ever = np.ones(n, bool)
            for h in range(H):
                t = warm + h
                a = c["prev_action"][:, t : t + 1]
                random = seedof(panel, left, dr, h, "dream")
                actual = c["position"][:, t : t + 1] - c["position"][:, t - 1 : t]
                if policy not in ("record", "engine"):
                    step = worlds[lead].sampled_step(state[lead], a, random)
                else:
                    step = actual
                cumulative += step
                pos = (state[lead].xy + step)[:, 0].cpu().numpy() + origin
                assert np.array_equal(pos, origin + (native[lead].xy + cumulative)[:, 0].cpu().numpy())
                truepos = oracle["pos"][:, h] if engine else absolute[roots + t]
                samepos = (pos == truepos).all(1)
                ever &= samepos
                targets, masks = zip(*[mem.score_at(x, t) for mem, x in zip(memory, pos)])
                target = torch.tensor(np.stack(targets), device="cuda")
                mask = torch.tensor(np.stack(masks), device="cuda")
                mm = torch.tensor(
                    oracle["mob"][:, h] if engine else mob_mask(truepos.astype(int), roots + t, animals),
                    device="cuda",
                )
                prevpos = oracle["pos"][:, h - 1] if engine and h else absolute[roots + t - 1]
                oldm = (
                    oracle["mob"][:, h - 1]
                    if engine and h
                    else mob_mask(prevpos.astype(int), roots + t - 1, animals)
                )
                offsets = OFF
                prior_cells = truepos[:, None] + offsets - prevpos[:, None]
                rr, cc = prior_cells[:, :, 0] + 3, prior_cells[:, :, 1] + 4
                inside = (rr >= 0) & (rr < 7) & (cc >= 0) & (cc < 9)
                old_visible = np.take_along_axis(oldm, (rr.clip(0, 6) * 9 + cc.clip(0, 8)).astype(int), axis=1)
                vanished = torch.tensor(inside & old_visible, device="cuda") & ~mm
                appeared = torch.tensor(inside & ~old_visible, device="cuda") & mm
                factual = torch.tensor(
                    (oracle["view"][:, h] if engine else tiles[roots + t, :63]).astype(int), device="cuda"
                )
                real = factual_rgb(c["frames"][:, t])
                loc = (pos[:, None] + OFF).clip(0, 63)
                ref_correct = {
                    name: (
                        (value[np.arange(n)[:, None], loc[..., 0], loc[..., 1]] == np.stack(targets))
                        & np.stack(masks)
                    ).sum(1)
                    for name, value in reference_grids.items()
                }
                signals = None
                previous_periphery = {k: state[k].p[:, 0].float() for k in run_order}
                generated = {}
                fine_read = {}
                first = run_order[0]
                leading = trial_worlds[first]
                generated[first] = leading.generate(state[first], c, t, step, random, quality=True)
                signals = generated[first][3]
                fine_read[first] = leading.last_fine
                for writer in ("ridge", "mub_min"):
                    remaining = [k for k in run_order[1:] if k[0] == writer]
                    while remaining:
                        block = []
                        seen_world = set()
                        for k in remaining:
                            if len(block) == 5:
                                break
                            if id(trial_worlds[k]) not in seen_world:
                                block.append(k)
                                seen_world.add(id(trial_worlds[k]))
                        sizes = parity.get(writer, {})
                        available = [i for i in range(2, len(block) + 1) if sizes.get(str(i), {}).get("usable")]
                        size = max(available, default=1)
                        block = block[:size]
                        if size > 1:
                            ret = followers(
                                worlds[writer, "none"],
                                [trial_worlds[k] for k in block],
                                [state[k] for k in block],
                                c,
                                t,
                                step,
                                random,
                                signals,
                            )
                        else:
                            k = block[0]
                            ret = [
                                trial_worlds[k].generate(state[k], c, t, step, random, fixed=signals, quality=True)
                            ]
                        for k, val in zip(block, ret):
                            generated[k] = val
                            fine_read[k] = trial_worlds[k].last_fine
                            remaining.remove(k)
                save("episode", names)
                save("driver", [driver] * n)
                save("policy", [policy] * n)
                save("draw", [dr] * n)
                save("h", [h + 1] * n)
                save("load", load)
                save("judge_valid", oracle["alive"][:, h] if engine else np.ones(n, bool))
                save("step", step[:, 0])
                save("action", a[:, 0])
                save("actual_step", actual[:, 0])
                save("pose_match", samepos)
                save("trajectory_match", ever.copy())
                new_mask = (target < 0) & torch.as_tensor(
                    (((pos[:, None] + OFF) >= 0) & ((pos[:, None] + OFF) < 64)).all(-1),
                    device="cuda",
                )
                changed = (target >= 0) & (target != factual)
                save("archive", mask.sum(1))
                save("mobs", mm.sum(1))
                save("new", new_mask.sum(1))
                save("vanished", vanished.sum(1))
                save("appeared", appeared.sum(1))
                save("changed", changed.sum(1))
                save("actual_terminal", c["terminated"][:, t])
                exemplar = engine and driver == "ridge" and example_ep in names and h in (0, 7, 15)
                if exemplar:
                    ix_example = names.index(example_ep)
                    example["ep"] = np.asarray(example_ep)
                    example[f"true_{h}"] = real[ix_example].cpu().numpy()
                    example[f"original_{h}"] = factual_rgb(original_data["frames"][:, t])[ix_example].cpu().numpy()
                for key in order:
                    prefix = "_".join(key) + "_"
                    save(prefix + "evaluated", np.full(n, key in state))
                    if key not in state:
                        for field in (
                            "camera_t",
                            "camera_c",
                            "conf",
                            "correct_known",
                            "reference_correct_known",
                            "archive_rgb",
                            "rgb",
                            "actual_correct",
                            "fine_rgb",
                            "mob_rgb",
                            "vanished_rgb",
                            "appeared_rgb",
                            "new_rgb",
                            "fresh_change_correct",
                            "reward_nll",
                        ):
                            save(
                                prefix + field,
                                np.zeros(
                                    n,
                                    dtype=(
                                        bool if field == "conf" else int if field.startswith("camera_") else float
                                    ),
                                ),
                            )
                        continue
                    w = trial_worlds[key]
                    st = state[key]
                    prev = previous_periphery[key]
                    new, cls, rgb, outputs, rnll = generated[key]
                    for x, y in zip(signals, outputs):
                        assert torch.equal(x, y)
                    assert torch.equal(st.xy, native[key].xy + cumulative)
                    ix, iy, ok = measured(prev, new, previous_class[key], cls)
                    previous_class[key] = cls
                    pred = cls.argmax(-1)
                    crop = (rgb - real).square().mean(-1)
                    true_fine = (
                        M.cell_pixels(M.crop(c["frames"][:, t : t + 1], outputs[0]))[:, 0].float() / 127.5 - 1
                    )
                    fine_mse = (fine_read[key] - true_fine).square().mean((1, 2))
                    prefix = "_".join(key) + "_"
                    if exemplar:
                        example[prefix + str(h)] = rgb[ix_example].cpu().numpy()
                    for k, v in dict(
                        camera_t=ix,
                        camera_c=iy,
                        conf=ok,
                        correct_known=((pred == target) & mask).sum(1),
                        reference_correct_known=ref_correct[key[0]],
                        archive_rgb=(crop * mask).sum(1),
                        rgb=crop.mean(1),
                        actual_correct=(pred == factual).sum(1),
                        fine_rgb=fine_mse,
                        mob_rgb=(crop * mm).sum(1),
                        vanished_rgb=(crop * vanished).sum(1),
                        appeared_rgb=(crop * appeared).sum(1),
                        new_rgb=(crop * new_mask).sum(1),
                        fresh_change_correct=((pred == factual) & changed).sum(1),
                        reward_nll=rnll,
                    ).items():
                        save(prefix + k, v)
                save("fix", signals[0][:, 0])
                save("ended", signals[2][:, 0])
        packed = {k: np.concatenate(v) for k, v in batch_rows.items()}
        assert all(len(a) == len(packed["h"]) for a in packed.values())
        temp = part.with_suffix(".partial.npz")
        np.savez_compressed(temp, **packed)
        temp.replace(part)
        for k, v in packed.items():
            data.setdefault(k, []).append(v)
        if example:
            np.savez_compressed(OUT / "example.npz", **example)
        print(stem, left + n, "/", len(items), round(time.perf_counter() - started, 1), "seconds", flush=True)
    if example:
        np.savez_compressed(OUT / "example.npz", **example)
    completed = partdir / "complete.partial.npz"
    np.savez_compressed(completed, **{k: np.concatenate(v) for k, v in data.items()})
    completed.replace(OUT / f"{stem}.npz")


if __name__ == "__main__":
    from .queue_case import execute

    execute(
        int(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        int(sys.argv[4]) if len(sys.argv) > 4 else 2,
        sys.argv[5] if len(sys.argv) > 5 else "none",
        sys.argv[6] if len(sys.argv) > 6 else None,
    )

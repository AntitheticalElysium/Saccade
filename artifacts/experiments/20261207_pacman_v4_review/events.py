"""Matched v2/v4 first-frame event audit on previously opened v2 DEV games."""
import importlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import StateReader, ghost_read

HERE = Path(__file__).resolve().parent
IMP = importlib.import_module
V4 = IMP("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")
LOC = IMP("artifacts.experiments.20261206_pacman_failure_localization.frozen_probes")
DETAIL = IMP("artifacts.experiments.20261205_state_display.fit_detail")
J = DETAIL.J
DEV = torch.device("cpu")
CHECKPOINT = V4.HERE / "run/world/ckpt_10.pt"
V2_READER = LOC.F.READER
V4_READER = V4.HERE / "run/judge/reader_ckpt_10.pt"


def fields(episode):
    return D.episode_fields(episode)


def tape(split):
    rows = map(json.loads, (DETAIL.HERE / "detail.jsonl").read_text().splitlines())
    store = {ep.key: (i, ep) for i, ep in enumerate(split)}
    out = {}
    for row in rows:
        if row["key"] in store:
            i, ep = store[row["key"]]
            truth = DETAIL.verify(ep, row)
            if truth is not None:
                out[i] = truth[:, 6] >= 0
    return out


def rgb(eps, rows):
    return np.stack([D.frames_of(eps[i], t, t)[0] for i, t in rows])


@torch.inference_mode()
def encode(model, eps, rows, pellets=False):
    features, dots = [], []
    for j in range(0, len(rows), 32):
        frames = rgb(eps, rows[j:j + 32])
        features.append(model.perception.periphery(torch.from_numpy(frames))[0].numpy())
        if pellets:
            dots.extend(map(J.pellet_states, frames))
    return np.concatenate(features), np.asarray(dots)


def ridge(x, y, regularization=.07):
    mean = x.mean(axis=0)
    std = x.std(axis=0).clip(.035)
    norm = (x - mean) / std
    offset = y.mean(axis=0)
    gram = norm.T @ norm / len(norm)
    gram.flat[::len(gram) + 1] += regularization
    weight = np.linalg.solve(gram, norm.T @ (y - offset) / len(norm))
    return lambda z: (z - mean) / std @ weight + offset


def train_rows(episodes, train_tape):
    rng = np.random.default_rng(40722)
    rows, state, lives, fruit = [], [], [], []
    for i, fruit_visible in train_tape.items():
        f = fields(episodes[i])
        phase, life = f["game_state"].numpy(), f["lives"].numpy()
        use = rng.choice(len(phase), min(36, len(phase)), replace=False)
        for condition in (phase == 1, phase == 2, phase == 3, phase == 4, fruit_visible):
            hits = np.flatnonzero(condition)
            use = np.union1d(use, rng.choice(hits, min(14, len(hits)), replace=False))
        rows.extend((i, int(t)) for t in use)
        state.extend(phase[use])
        lives.extend(life[use])
        fruit.extend(fruit_visible[use])
    return rows, np.asarray(state), np.asarray(lives), np.asarray(fruit)


def fit(model, episodes, fitting):
    rows, phase, lives, fruit = fitting
    p, dots = encode(model, episodes, rows, pellets=True)
    x = p.reshape(len(p), -1)
    print("reader fit frames", len(p), "phase", np.bincount(phase).tolist(), "fruit", fruit.sum(), flush=True)
    phase_read = ridge(x, np.eye(6, dtype=np.float32)[phase])
    life_read = ridge(x, np.eye(6, dtype=np.float32)[lives])
    fruit_read = ridge(x, fruit.astype(np.float32))
    r, c = (J.PELLETS * J.TILE + [J.SPOT[0], J.PAD + J.SPOT[1]]).T
    cell = r // 32 * 9 + c // 32
    local = []
    for s, block in enumerate(cell):
        valid = dots[:, s] >= 0
        local.append(ridge(p[valid, block], dots[valid, s].astype(np.float32), .025))

    def read(z):
        x = z.reshape(len(z), -1)
        return dict(phase=phase_read(x).argmax(-1), lives=life_read(x).argmax(-1),
                    fruit=fruit_read(x) >= .5,
                    dots=np.stack([f(z[:, block]) >= .5 for block, f in zip(cell, local)], 1))

    return read


def cohorts(episodes, dev_tape):
    archived = LOC.HERE / "run"
    terminal = json.loads((archived / "events_visible.json").read_text())
    restarts = json.loads((archived / "frozen_probes.json").read_text())["clock"]["roots"]
    fright = json.loads((archived / "frightened.json").read_text())
    result = {k: [] for k in ("fruit_spawn", "fruit_exit", "fruit_persists", "fruit_absent",
                              "maze_clear", "resume", "pellet_play")}
    for i, series in dev_tape.items():
        s = fields(episodes[i])["game_state"].numpy()
        active = (s[1:] == 0) & (s[:-1] == 0)
        candidates = (series[1:] & ~series[:-1], ~series[1:] & series[:-1],
                      series[1:] & series[:-1], ~series[1:] & ~series[:-1])
        for k, c in zip(tuple(result)[:4], candidates):
            hits = np.flatnonzero(active & c) + 1
            hits = hits[hits >= 96]
            if len(hits):
                t = hits[0] if k in ("fruit_spawn", "fruit_exit") else hits[len(hits) // 2]
                result[k].append((i, int(t)))
    for i in np.random.default_rng(40722).permutation(len(episodes)):
        s = fields(episodes[i])["game_state"].numpy()
        r = fields(episodes[i])["rewards"].numpy()
        masks = (("maze_clear", (s[1:] == 3) & (s[:-1] == 0)),
                 ("resume", (s[1:] == 0) & (s[:-1] == 1)),
                 ("pellet_play", (s[1:] == 0) & (s[:-1] == 0) & (r == 10)))
        for k, mask in masks:
            hits = np.flatnonzero(mask) + 1
            hits = hits[hits >= 96]
            if len(hits) and len(result[k]) < 24:
                result[k].append((int(i), int(hits[len(hits) // 2])))
    result.update(ready=restarts[:24], early_ready=[(i, t - 8) for i, t in restarts[:24]])
    for name in ("terminal", "pre_terminal", "visible_death"):
        result[name] = terminal[name]["roots"]
    for name in ("onset", "offset", "ordinary"):
        result["fright_" + name] = fright[name]["roots"]
    return {k: v[:24] for k, v in result.items() if v}


@torch.inference_mode()
def roll(model, cfg, warm_fn, episodes, rows, reader, head, mode):
    cache, _, belief, clean, record, shapes = LOC.F.FIRST.P.stack_snaps(
        [warm_fn(model, cfg, episodes, i, t, 96) for i, t in rows])
    actions = torch.tensor([int(fields(episodes[i])["actions_taken"][t - 1]) for i, t in rows])[:, None]
    rewards = torch.tensor([float(fields(episodes[i])["rewards"][t - 1]) for i, t in rows])
    look = torch.full((len(rows), 1, 2), 4, dtype=torch.long)
    real = model.perception(torch.from_numpy(rgb(episodes, rows))[:, None], look).parts()
    result = {}
    for seed in ("factual", 40732, 40809):
        if seed == "factual":
            parts = real
        else:
            parts = M.sample(model.denoiser, shapes, actions, (model.belief.memory(belief), record[:, None]),
                             look, cache, cfg, torch.Generator().manual_seed(seed + rows[0][0]))
        values = reader(parts[0][:, 0].numpy())
        if mode.startswith("fright_"):
            pred = head.ghosts(parts[0][:, 0].float())
            _, frightened = ghost_read(pred, head.ghost_thresholds[:4], float(head.ghost_thresholds[4]))
            values["fright"] = np.asarray([bool(x) for x in frightened])
        if mode in ("terminal", "pre_terminal"):
            _, states = model.record.scan(model.record.input(*parts[:2], look),
                                          torch.zeros(len(rows), 1, dtype=torch.bool), clean)
            embed = model.belief.percept_embed(M.Percept(*parts, look), states)
            h = model.outcome.features(belief[:, 0], embed[:, 0])
            values["done_prob"] = model.outcome.cont_logit(h, rewards).neg().sigmoid().numpy()
        result[str(seed)] = values
    return result


def judge(model, cfg, warm, head, fit_rows, data, panels, dev_tape, save):
    read = fit(model, data["train"], fit_rows)
    episodes = data["dev"]
    result = {}
    for name, rows in panels.items():
        record = {str(k): {} for k in ("factual", 40732, 40809)}
        f = [fields(episodes[i]) for i, t in rows]
        truth = {k: np.array([int(row[k][t]) for row, (_, t) in zip(f, rows)]) for k in ("game_state", "lives")}
        needs_dots = name == "pellet_play"
        if needs_dots:
            truth["dots"] = np.stack([J.pellet_states(im) for im in rgb(episodes, rows)])
            prior = np.stack([J.pellet_states(im) for im in rgb(episodes, [(i, t - 1) for i, t in rows])])
        if name.startswith("fruit_"):
            truth["fruit"] = np.asarray([dev_tape[i][t] for i, t in rows])
        for j in range(0, len(rows), 8):
            part = rows[j:j + 8]
            sl = slice(j, j + len(part))
            for kind, readout in roll(model, cfg, warm, episodes, part, read, head, name).items():
                facts = dict(phase=readout["phase"], phase_correct=readout["phase"] == truth["game_state"][sl],
                             lives_correct=readout["lives"] == truth["lives"][sl])
                if "fruit" in truth:
                    facts["fruit_present"] = readout["fruit"]
                    facts["fruit_correct"] = readout["fruit"] == truth["fruit"][sl]
                if needs_dots:
                    dot = truth["dots"][sl]
                    mask = dot >= 0
                    facts["pellet_board_accuracy"] = ((readout["dots"] == dot) & mask).sum(1) / mask.sum(1)
                    prev = prior[sl]
                    changed = (prev == 1) & (dot == 0)
                    facts["visible_removals"] = changed.sum(1)
                    facts["removals_read"] = (changed & ~readout["dots"]).sum(1)
                for attr in ("fright", "done_prob"):
                    if attr in readout:
                        facts[attr] = readout[attr]
                for key, values in facts.items():
                    record[kind].setdefault(key, []).extend(values.tolist())
        result[name] = dict(rows=rows, actual={k: v.tolist() for k, v in truth.items() if k != "dots"}, readout=record)
        save(result)
        print(name, len(rows), [sum(q["phase_correct"]) for q in record.values()],
              [sum(q.get("fruit_correct", [])) for q in record.values()], flush=True)
    return result


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})
    train_tape, dev_tape = [tape(eps[k]) for k in ("train", "dev")]
    choices = cohorts(eps["dev"], dev_tape)
    primary = ("ready", "early_ready", "terminal", "pre_terminal", "fright_onset", "fright_offset", "fright_ordinary")
    choices = {name: choices[name] for name in dict.fromkeys((*primary, *choices))}
    fit_rows = train_rows(eps["train"], train_tape)
    assert set(train_tape) and set(dev_tape)
    for tag, load, ckpt, warm, reader in (
            ("v4", V4.S.load, CHECKPOINT, V4.warm_short, V4_READER),
            ("v2", LOC.load_world, LOC.F.V2, LOC.SHORT.warm_short, V2_READER)):
        if len(sys.argv) > 1 and tag != sys.argv[1]:
            continue
        display = StateReader(reader)
        sha = T.file_sha256(ckpt)
        assert display.world_sha256 == sha
        world, cfg = load(ckpt, DEV)
        def save(panels):
            target = HERE / f"events_{tag}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(checkpoint_sha256=sha, panels=panels), indent=2) + "\n")
            temporary.replace(target)
        judge(world, cfg, warm, display, fit_rows, eps, choices, dev_tape, save)
        del world


if __name__ == "__main__":
    main()

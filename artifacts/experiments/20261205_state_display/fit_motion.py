"""Fit and calibrate causal heading on a second set of sampled factual frame pairs."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from artifacts.pacman_display.detail import HeadingMotion
from artifacts.pacman_display.readers import ARCHIVE, StateReader

from .fit import positions
from .fit_detail import HERE, predict, readings


def examples(split, samples, tape, reader):
    rng = np.random.default_rng(1206)
    with np.load(ARCHIVE / f"tokens_{split}.npz") as bank:
        p, offsets = bank["P"], bank["offsets"]
    indices, heading, ep = [], [], []
    for row in samples:
        if row["split"] == split:
            i = row["index"]
            recorded = np.asarray(tape[row["key"]]["values"])
            select = rng.choice(len(recorded) - 1, min(len(recorded) - 1, 192), replace=False) + 1
            indices.extend(offsets[i] + select)
            heading.extend(recorded[select, 5] - 1)
            ep.extend(np.full(len(select), i))
    indices = np.asarray(indices)
    x = torch.from_numpy(p[indices])
    xy, conf = positions(reader.player, x)
    prev, conf_prev = positions(reader.player, torch.from_numpy(p[indices - 1]))
    xy = xy.masked_fill((conf < reader.player_threshold)[:, None], float("nan"))
    prev = prev.masked_fill((conf_prev < reader.player_threshold)[:, None], float("nan"))
    with torch.no_grad():
        appearance = torch.cat([reader.detail(a.float(), b)[1] for a, b in zip(x.split(192), xy.split(192))])
    return appearance, xy, prev, torch.tensor(heading), torch.tensor(ep)


def quality(h, labels, valid, threshold):
    confidence, heading = h.softmax(-1).max(-1)
    show = valid & (confidence >= threshold)
    hits = int(((heading == labels) & show).sum())
    return {"accuracy": hits / max(int(show.sum()), 1), "coverage": int(show.sum()) / int(valid.sum()),
            "shown": int(show.sum()), "labeled": int(valid.sum())}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1205)
    path = HERE / "display_detail.pt"
    reader = StateReader(path)
    samples = json.loads((HERE / "detail_jobs.json").read_text())
    report = json.loads((HERE / "detail_report.json").read_text())
    samples = [x for x in samples if x["key"] not in report["rejected"]]
    tape = {r["key"]: r for r in map(json.loads, (HERE / "detail.jsonl").read_text().splitlines())}
    x, y, prior, labels, ep = examples("train", samples, tape, reader)
    valid = (labels >= 0) & y[:, 0].isfinite()
    fit = (valid & (ep % 5 != 0)).nonzero().flatten()
    cal = valid & (ep % 5 == 0)
    motion = HeadingMotion()
    opt = torch.optim.AdamW(motion.parameters(), lr=.002)
    for _ in range(750):
        b = fit[torch.randint(len(fit), (128,))]
        logits = motion(x[b], y[b], prior[b])
        loss = F.cross_entropy(logits, labels[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    thresholds = (.5, .6, .7, .75, .8, .85, .9, .95, .98)
    with torch.no_grad():
        cal_logits = motion.eval()(x, y, prior)
        checks = {t: quality(cal_logits, labels, cal, t) for t in thresholds}
        choices = [t for t in thresholds if checks[t]["accuracy"] >= .94 and checks[t]["coverage"] >= .50]
        best = min(choices) if choices else max(thresholds, key=lambda t: checks[t]["accuracy"] * checks[t]["coverage"] ** .25)
        z, cur, before, direction, _ = examples("dev", samples, tape, reader)
        use = (direction >= 0) & cur[:, 0].isfinite()
        forecast = motion(z, cur, before)
        full = {"appearance_only": quality(z, direction, use, reader.detail_thresholds[2]),
                "appearance_and_motion": quality(forecast, direction, use, best),
                "calibration": checks[best], "heading_threshold": best}
    data, _ = torch.load(HERE / "detail_data.pt", map_location="cpu", weights_only=True)
    tr, dv = (data[k] for k in ("train", "dev"))
    ic = (tr["id"] % 5 == 0).nonzero().flatten()
    iv = torch.arange(len(dv["p"]))
    cal_out = predict(reader.detail, tr, ic)
    dv_out = predict(reader.detail, dv, iv)
    th = reader.detail_thresholds.copy()
    checks = {t: readings(cal_out, tr, ic, [*th[:3], t])["fruit"] for t in (*thresholds, .99)}
    choices = [t for t in checks if checks[t]["precision"] >= .95 and checks[t]["recall"] >= .8]
    fruit = max(choices, key=lambda t: checks[t]["recall"]) if choices else max(checks, key=lambda t: checks[t]["recall"] * checks[t]["precision"] ** 2)
    full.update(fruit_before=readings(dv_out, dv, iv, th)["fruit"],
                fruit_after=readings(dv_out, dv, iv, [*th[:3], fruit])["fruit"], fruit_threshold=fruit,
                fruit_calibration=checks[fruit])
    advanced = torch.load(path, map_location="cpu", weights_only=True)
    advanced.update(heading_motion=motion.state_dict(), heading_motion_threshold=best,
                    detail_thresholds=[*th[:3], fruit])
    tmp = path.with_suffix(".tmp")
    torch.save(advanced, tmp)
    tmp.replace(path)
    (HERE / "detail_motion.json").write_text(json.dumps(full, indent=2) + "\n")
    print(json.dumps(full, indent=2), flush=True)


if __name__ == "__main__":
    main()

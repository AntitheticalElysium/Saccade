"""Clock shadow acquisition and the complete 600-site bootstrap. This is a timing replay on warmed weights."""

import sys, json
import numpy as np
from unittest.mock import patch
import torch
from saccade import train as T, model as M, predictive_eye as PE
from . import train
from .common import folder, load, dump
from .timing import timed
from contextlib import nullcontext
from .spatial import installed
from saccade import data as D


def diagnostics(seed, arm, cfg, path):
    ck = torch.load(path / "latest.pt", map_location="cuda", weights_only=False)
    m = M.M0(cfg).cuda()
    m.load_state_dict(ck["model"])
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    split = D.load_split(cfg)["train"]
    streams = D.Streams(split, 16, 8, ck["world_seed"], D.frame_offsets(split), cfg["memory"]["sensor"])
    streams.load_state(ck["streams"])
    chunk = streams.next(64)

    # As in encoder_diagnostics, always measure one stream of 64, on the warmed incoming state.
    def call():
        return T.encoder_diagnostics(
            m,
            chunk,
            M.carry_rows(ck["carry"], [0]),
            ck["cache"][:1].clone(),
            None,
            cfg,
            np.ones(16, dtype=bool),
            12500,
            None,
            ck["record"][:1].clone(),
            None,
            {k: v[:1].clone() for k, v in ck["place"].items()},
        )

    with installed() if arm == "spatial" else nullcontext():
        call()
        return float(np.mean([timed(call)[0] for _ in range(3)]))


def main(arm):
    torch.set_num_threads(2)
    seed = 73034
    tag = "early_" + arm
    path = folder(seed, tag)
    path.mkdir(exist_ok=True)
    if (path / "early.json").exists():
        if not (path / "diagnostics.json").exists():
            dump(path / "diagnostics.json", dict(seconds=diagnostics(seed, arm, T.load_cfg(), path)))
        return
    cfg = T.load_cfg()
    start = 736
    lengths = (32, 152, 32, 32)
    assert start + lengths[0] == cfg["fixation"]["predictive_eye"]["label_after_frames"] // 1024
    if not (path / "latest.pt").exists():
        ck = load(folder(seed, "native") / "latest.pt")
        assert ck["experiment"] == (seed, "native", 256, 24)
        m = M.M0(cfg).cuda()
        eye = PE.Controller(m, cfg, path, torch.device("cuda"), ck["world_seed"])
        ck["fixation_controller"] = eye.state()
        ck["state"] = dict(update=start, frames=start * 1024, next_ckpt=1)
        for k in ("experiment", "motion", "motion_opt"):
            ck.pop(k)
        T.atomic_checkpoint(ck, path / "latest.pt")
        del m, eye, ck
        torch.cuda.empty_cache()
    # Last 32 steps price the pre-shortcut portion *if* the first release succeeds.
    # This private fork is discarded. It never supplies any quality or release test.
    normal = PE.Controller.prepare

    def price(self, chunk, streams, carry, belief, record, frames, update):
        if update == start + 216:
            assert self.initialized and self.served_version == 0
            self.published.load_state_dict(self.candidate.state_dict())
            self.served_version = self.version
            self.mixture.fill_(self.settings["learned_share"])
        return normal(self, chunk, streams, carry, belief, record, frames, update)

    with (
        patch.object(train, "fixture", lambda *args: (cfg, start)),
        patch.object(PE.Controller, "prepare", price),
    ):
        train.fit(seed, arm, sum(lengths), 0, tag=tag)
    rows = [json.loads(x) for x in (path / "predictive_gaze.jsonl").read_text().splitlines()]
    times = np.array([json.loads(x)["sec_per_update"] for x in (path / "log.jsonl").read_text().splitlines()])
    first = next(i for i, row in enumerate(rows) if row["version"])
    assert first == 183 and rows[first]["labels"] == 608
    assert all(r["learned_fraction"] == 0 for r in rows[:216])
    assert rows[215]["version"] == 9 and all(r["learned_fraction"] > 0.79 for r in rows[216:])
    report = {
        "before": float(times[4:32].mean()),
        "bootstrap_total": float(times[32:184].sum()),
        "shadow": float(times[184:216].mean()),
        "active_before_shortcuts": float(times[220:].mean()),
        "actor_start_s": float(times[216:220].sum() - 4 * times[220:].mean()),
        "startup": float(times[:4].sum() - 4 * times[4:32].mean()),
        "at_700": float(times[first]),
        "labels": rows[first]["labels"],
    }
    dump(path / "early.json", report)
    print("early", arm, report, flush=True)
    dump(path / "diagnostics.json", dict(seconds=diagnostics(seed, arm, cfg, path)))


if __name__ == "__main__":
    main(sys.argv[1])

"""AP1-P4 on Codex's sealed v4 turn/straight panel (20261206_demo_failure_audit/panel.py; PLAN.md, Judging), unchanged
except for two things:
- the world is loaded with this arm's loader (saccade's refuses v4);
- the 48-frame warm-up gives the denoiser the capped record: x + c / (1 - s_ctx) (drawn - x) with the warm-up's own
  context draws (session.py's law), where v2 read the clean one.
Two native draws per root at the panel's seeds, the reader refitted on this checkpoint (readers_v4.py). Then the pairing
against v2's saved tracks (the same roots and seeds): both commands right, root by root.
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.panel_v4 CKPT READER NAME"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import StateReader

HERE = Path(__file__).resolve().parent
PANEL = importlib.import_module("artifacts.experiments.20261206_demo_failure_audit.panel")
SHORT = PANEL.SHORT
S = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.session")


def warm_short(model, cfg, episodes, i, end, length):
    """short_prefix.warm_short with the denoiser's record written at the capped law (its noisy-record branch)."""
    den = model.denoiser
    start = end - length
    k = den.k_max
    cs = cfg["edm"]["shortcut"]["context_signal"]
    seed = 22518 + 331 * i
    fix = D.fixation_prior(np.random.default_rng(seed), (end,))[start:]
    data = T.tensors(D.gather(episodes, [[(i, 1, t, *f) for t, f in zip(range(start, end), fix)]]), torch.device("cpu"))
    data["first"][:, 0] = True
    data["prev_action"][:, 0] = -1
    obs = model.perception(data["frames"], data["fixation"])
    shapes = [p.shape[2:] for p in obs.parts()]
    pieces = []
    g = torch.Generator().manual_seed(seed)
    pts = sorted({0, *range(64, end, 64), end})
    for a, b in zip(pts[:-1], pts[1:]):
        noise = tuple(torch.randn((1, b - a, *s), generator=g) for s in shapes)
        if b > start:
            pieces.append(tuple(z[:, max(0, start - a):] for z in noise))
    n = tuple((1 - cs / k) * torch.cat(chunks, 1) + cs / k * x for chunks, x in zip(zip(*pieces), obs.parts()))
    zero = model.record.zero(1)
    raw_rows, raw = model.record.scan(obs.p, data["first"], zero)
    scale = cfg["record"]["denoiser_noise"] / (1 - cs / k)
    capped_rows, capped = model.record.scan(obs.p + scale * (n[0] - obs.p), data["first"], zero)
    embed = model.belief.percept_embed(obs, raw)
    tokens = model.belief.tokens(embed, data["reward"], data["terminated"], data["action"])
    y, carry = model.belief(tokens, model.belief.initial(1))
    b_pred = torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]), 1)
    width = den.window * sum(b.temporal for b in den.blocks)
    cut = lambda x: x[:, -width:]
    prev = cut(data["prev_action"])
    code = torch.full_like(prev, M.shortcut_code(cs, k.bit_length() - 1, k))
    cache = SHORT.P.prefill(den, tuple(map(cut, n)), code, prev, (model.belief.memory(cut(b_pred)), cut(capped_rows)), cut(obs.fix))
    return cache, carry, y[:, -1:], raw[:, -1], capped[:, -1], tuple(shapes)


def both(panel, tracks):
    """Per draw and root: both commands' first directions right (short_prefix's rule)."""
    out = []
    for d in range(2):
        r = SHORT.directions(panel, {k: v[d] for k, v in tracks.items()})
        out.append(r["turn"] & r["straight"])
    return np.stack(out)


@torch.inference_mode()
def main():
    ckpt, reader_path, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(6)
    out = HERE / "run" / "judge"
    panel = json.loads((PANEL.HERE / "run" / "sealed_v4_dev.json").read_text())
    eps = D.load_split(json.loads((D.ROOT / PANEL.CORPUS / "loader_options.json").read_text()))["dev"]
    reader = StateReader(reader_path)
    assert reader.world_sha256 == T.file_sha256(ckpt), "the reader was fitted to another checkpoint"
    model, cfg = S.load(ckpt, torch.device("cpu"))
    SHORT.warm_short = warm_short
    report = {"world_sha256": reader.world_sha256, "panel_split": "dev"}
    report["draws"], tracks = PANEL.evaluate(panel, model, cfg, eps, reader)
    np.savez(out / f"{name}_dev_tracks.npz", **tracks)
    report["factual_reader_floor"] = PANEL.factual_floor(panel, model, eps, reader)
    v2 = dict(np.load(PANEL.HERE / "run" / "v2_dev_tracks.npz"))
    a, b = both(panel, v2), both(panel, tracks)
    diff = b.mean(0) - a.mean(0)                                         # per root, over the two draws
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(5000)]
    report["paired_vs_v2"] = {"v2_both": a.sum(1).tolist(), name + "_both": b.sum(1).tolist(),
                              "mean_diff_per_root": float(diff.mean()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}
    (out / f"{name}_dev_panel_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("paired_vs_v2",)}, indent=2),
          [d["both_first_directions_correct"] for d in report["draws"]], "floor", report["factual_reader_floor"]["both_first_directions_correct"], flush=True)


if __name__ == "__main__":
    main()

"""Read-only audit checks. No world-model updates; outputs belong to this review."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
E = importlib.import_module("artifacts.experiments.20261030_fovea_placement.evaluate")
F = importlib.import_module("artifacts.experiments.20261030_fovea_placement.finetune")
PM = E.PM
D, TR = E.D, E.TR
torch.set_num_threads(6)
results = {}


def save():
    (OUT / "cpu_checks.json").write_text(json.dumps(results, indent=2) + "\n")


ck = torch.load(F.BASE, map_location="cpu", weights_only=False, mmap=True)
cfg = ck["cfg"]
split = D.load_split(cfg)
off = D.frame_offsets(split["train"])
place = np.load(F.HERE / "place_train.npy", mmap_mode="r")
streams = []
for cls, kw in [(D.Streams, {}), (F.GuidedStreams, {}), (F.GuidedStreams, {"place": place})]:
    s = cls(split["train"], cfg["data"]["streams"], 8, seed=1, targets_offsets=off, **kw)
    s.load_state(copy.deepcopy(ck["streams"]))
    streams.append(s)

# Compare the actual emitted records, including reset/queue crossings, without decoding images.
gather = D.gather
D.gather = lambda episodes, recs, offsets: recs
try:
    changed = total = 0
    for _ in range(4):
        a, b, g = [s.next(256) for s in streams]
        assert a == b
        assert [[r[:3] if r else None for r in row] for row in a] == [[r[:3] if r else None for r in row] for row in g]
        assert streams[0].rng.bit_generator.state == streams[2].rng.bit_generator.state
        for ar, gr in zip(a, g):
            for r, q in zip(ar[8:], gr[8:]):
                total += 1
                changed += r[3:] != q[3:]
    restored = F.GuidedStreams(split["train"], 16, 8, 1, targets_offsets=off, place=place)
    restored.load_state(copy.deepcopy(streams[2].state()))
    assert restored.next(256) == streams[2].next(256)
    results["streams"] = {"records_compared": total, "fixations_changed": changed,
                          "random_subclass_matches_canonical": True, "episode_and_rng_match": True,
                          "guided_stream_resume_matches": True}
finally:
    D.gather = gather
save()

# Exercise the reader path with a deliberately unqualified, ambiguous reader.
enc = [{"p": torch.zeros(2, 81, 16), "g": torch.zeros(2, 9, 64), "v": torch.zeros(2, 8),
        "fix": torch.ones(2, 2, dtype=torch.long)}]
Ltiny = {"ep_T": np.array([1]), "s_body": np.array([[0, 0, 0, 0], [1, 0, 1, 0]]),
         "s_inv": np.array([[0]*12, [1]*12])}
rd, qual = E.readers(enc, Ltiny, enc, Ltiny, enc, enc)
ro = E.reader_outcomes({"row_ctx": np.array([0]), "gen_p": np.zeros((1, 81, 16))},
                       [(0, 1)], [(65, "drink", 0, 1, True)], enc, rd, None, "periphery")
results["unqualified_reader"] = {"qualification": qual["p"]["drink"],
                                 "nevertheless_returns_production_success": "gen_end" in ro}

# A table example returns before any glimpse reader/projection can run.
class TableReader:
    def __call__(self, x):
        logits = torch.zeros(len(x), 17)
        logits[:, E.CAT.TABLE] = 1
        return {"terr": logits}

olddev = E.DEV
E.DEV = torch.device("cpu")
table = E.reader_outcomes({"row_ctx": np.array([0]), "gen_p": np.zeros((1, 81, 16)), "gen_v": np.zeros((1, 8))},
                          [(0, 1)], [(20, "table", 0, 1, True)], enc, rd, TableReader(), "glimpse")
E.DEV = olddev
results["table_glimpse"] = {"returned_keys": list(table), "has_glimpse_readout": any("glimpse" in k for k in table)}
save()

# Verify current real-token qualification using the unchanged checkpoint's existing full caches.
cache_dir = ROOT / "artifacts/experiments/20261028_saccade_p1_dissection"
tr = torch.load(cache_dir / "real_train.pt", weights_only=False, mmap=True)
dv = torch.load(cache_dir / "real_dev.pt", weights_only=False, mmap=True)
Ltr = dict(np.load(ROOT / "artifacts/eda/s0/s0_train400_labels.npz"))
Ldv = dict(np.load(ROOT / "artifacts/eda/s0/s0_dev_labels.npz"))
results["actual_periphery_readers"] = {}
for name, (cell, arr, col) in E.HUD_CELLS.items():
    xtr = torch.cat([r["p"][:, cell].half().float() for r in tr])
    xdv = torch.cat([r["p"][:, cell].half().float() for r in dv])
    ytr, ydv = Ltr[arr][:, col].clip(min=0), Ldv[arr][:, col].clip(min=0)
    means = E.nearest_means(xtr, ytr)
    pred = E.read(means, xdv)
    known = np.isin(ydv, list(means))
    results["actual_periphery_readers"][name] = {
        "accuracy_on_known": float((pred[known] == ydv[known]).mean()),
        "unknown_rows": int((~known).sum()),
        "per_value": {str(v): {"n": int((ydv == v).sum()), "accuracy": float((pred[ydv == v] == v).mean())}
                      for v in np.unique(ydv)}}
save()

# Count failures that the declared random-row hallucination control actually sees.
ctx = E.CAT.contexts(Ldv, dv, np.random.default_rng(2031))[0]
fc = E.FC.contexts(Ldv, dv, np.random.default_rng(2029))
s_off, a_off = PM.offsets(Ldv)
rand = fc["random"][:1000]
g = np.array([s_off[r[0]] + r[1] - 1 for r in rand])
a = np.array([Ldv["t_action"][a_off[r[0]] + r[1] - 1] for r in rand])
ids = PM.context_ids(Ldv)
rule = {int(k): tuple(v) for k, v in json.loads((F.HERE / "map.json").read_text())["rule"].items()}
results["random_control"] = {"rows": len(rand), "per_event": {}}
for name, (cell, arr, col) in E.HUD_CELLS.items():
    before, after = E.hud_value(Ldv, name, g), E.hud_value(Ldv, name, g + 1)
    targeted = np.array([int(ids[x]) in rule and PM.COVER[(rule[int(ids[x])][0]-1)*7 + rule[int(ids[x])][1]-1, cell]
                         for x in g])
    event_rows = set((r[0], r[1]) for r in ctx.get(name, []))
    is_catalogue = np.array([(r[0], r[1]) in event_rows for r in rand])
    results["random_control"]["per_event"][name] = {
        "unchanged_rows": int((before == after).sum()),
        "unchanged_under_targeting_context": int(((before == after) & targeted).sum()),
        "catalogue_context_rows_after_catalogue_cap": int(is_catalogue.sum()),
        "context_rows_with_no_plus_one": int((is_catalogue & (after != before + 1)).sum())}
save()
print(json.dumps(results, indent=2), flush=True)

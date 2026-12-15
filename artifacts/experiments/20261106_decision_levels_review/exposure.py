"""CPU-only census of the exact 750-update continuation stream; no images or models evaluated.

Uses the saved stream/RNG state and canonical Streams.next. Only gather is replaced in this
process, by label indexing. Controller.prepare changes stored gaze coordinates, not the
episode queue, time indices, or Streams RNG; those coordinates are irrelevant to this census.
Reported high-noise counts are expectations under each arm, not actual CUDA random draws.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import gc, importlib, json, math
from pathlib import Path
import numpy as np
import torch

F = importlib.import_module("artifacts.experiments.20261106_decision_levels.finetune")
HERE = Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1)
    ck = torch.load(F.CKPT, map_location="cpu", weights_only=False)
    cfg, state = ck["cfg"], ck["streams"]
    del ck
    gc.collect()
    split = F.D.load_split(cfg)
    L = np.load(F.CV.LABELS / "s0_train_labels.npz")
    lengths = L["ep_T"]
    soff = np.r_[0, np.cumsum(lengths + 1)]
    emap = {(int(s), int(o)): i for i, (s, o) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}
    sleep, energy = L["s_sleep"], L["s_body"][:, 3]
    counts = dict(emitted=0, reset_frames=0, transitions=0, asleep=0, asleep_e9=0,
                  asleep_e9_wakes=0, asleep_below9=0, asleep_below9_wakes=0)
    all_ep, e9_ep = set(), set()
    by_update = []
    prefix = cfg["data"]["context_prefix"]
    def label_gather(episodes, recs, offsets=None):
        for row in recs:
            for rec in row[prefix:]:
                counts["emitted"] += 1
                i, _, t = rec[:3]
                e = emap[(episodes[i].shard, episodes[i].slot)]
                all_ep.add(e)
                if t == 0:
                    counts["reset_frames"] += 1
                    continue
                counts["transitions"] += 1
                g = soff[e] + t - 1
                if not sleep[g]:
                    continue
                counts["asleep"] += 1
                n = "asleep_e9" if energy[g] >= 9 else "asleep_below9"
                counts[n] += 1
                counts[n + "_wakes"] += int(not sleep[g + 1])
                if n == "asleep_e9":
                    e9_ep.add(e)
        return None
    F.D.gather = label_gather
    streams = F.D.Streams(split["train"], cfg["data"]["streams"], prefix, seed=1)
    streams.load_state(state)
    for u in range(F.UPDATES):
        streams.next(F.STEPS)
        if (u + 1) % 100 == 0 or u + 1 == F.UPDATES:
            by_update.append(dict(update=u + 1, **counts))
    p = 0.5 * math.erfc((math.log(10) + .4) / (1.2 * math.sqrt(2)))
    probs = {"C": p, "H": .25 + .75 * p, "F_given_asleep": .8 + .2 * p}
    result = {"checkpoint": str(F.CKPT), "updates": F.UPDATES,
              "counts": counts, "unique_episodes": len(all_ep), "unique_e9_episodes": len(e9_ep),
              "probability_sigma_above10": probs,
              "expected_target_draws_above10": {a: {k: counts[k] * q for k in ("asleep", "asleep_e9", "asleep_e9_wakes", "asleep_below9")}
                                               for a, q in probs.items()},
              "by_update": by_update}
    (HERE / "EXPOSURE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)

if __name__ == "__main__":
    main()

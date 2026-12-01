"""Does training reset the location code of lanes that are not stepping? (11-26, diagnosis.) StreamBatch passes t = 0
for lanes whose frame at a step is cached or invalid, and PlaceMemory.predict zeroed the code where t == 0. Over stage B's
first 60 chunks, this counts the lanes whose code went to zero mid-episode while not stepping. Before the fix (commit
8fe31a60's place.py) it found 259 resets, every lane affected; after it (predict's active mask), 0. RESET_CHECK=before calls predict without the mask, as before the fix.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/reset_check.py
"""
import importlib, json, os, numpy as np, torch
BEFORE = os.environ.get("RESET_CHECK") == "before"
W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, PR, S2, D, TR = W.PL, W.PR, W.S2, W.D, W.TR
DEV = W.DEV
parts = PL.load()
ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
model, cfg = S2.AI.load(S2.P15); model.eval()
d, P = cfg["data"], cfg["data"]["context_prefix"]
split = D.load_split(cfg)
streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
streams.load_state(ck["streams"])
spos, start = PR.label_positions(split["train"])
sb = W.StreamBatch(parts, d["streams"], split["train"], spos, start)
mem = sb.mem
orig = mem.predict
ev = []
cur = {}
def predict(t, a, dd, sensed=None, active=None):
    before = mem.path.clone()
    out = orig(t, a, dd, sensed) if BEFORE else orig(t, a, dd, sensed, active=active)
    act = set(cur["new"])
    for b in range(mem.B):
        if b not in act and sb.last[b] >= 1 and float(before[b].abs().sum()) > 0 and float(mem.path[b].abs().sum()) == 0:
            ev.append((cur["u"], cur["j"], b, sb.ep[b], sb.last[b]))
    return out
mem.predict = predict
# record which lanes are new at each step by wrapping read (called right after predict with the same tt)
_feats = W.StreamBatch.feats
for u in range(60):
    chunk = streams.next(64)
    fr = torch.as_tensor(chunk["frames"], device=DEV); fx = torch.as_tensor(chunk["fixation"], device=DEV)
    with torch.no_grad(), TR.autocast(DEV, cfg):
        Pc = model.perception(fr, fx)
    ei, ts, valid = chunk["ep_index"], chunk["ts"], chunk["valid"]
    # the lanes that will be new at each j, computed as StreamBatch does (before it runs)
    newj = {}
    ep, last = list(sb.ep), list(sb.last)
    for j in range(ei.shape[1]):
        nw = []
        for b in range(mem.B):
            if not valid[b, j] or ei[b, j] < 0: continue
            e, t = int(ei[b, j]), int(ts[b, j])
            if e != ep[b] or (t == 0 and last[b] >= 0): ep[b], last[b] = e, -1
            if t <= last[b]: continue
            nw.append(b); last[b] = t
        newj[j] = nw
    js = iter([j for j in range(ei.shape[1]) if newj[j]])
    def pred2(t, a, dd, sensed=None, active=None, _js=js):
        j = next(_js); cur.update(u=u, j=j, new=newj[j]); return predict(t, a, dd, sensed, active=active)
    mem.predict = pred2
    sb.feats(chunk, Pc)
res = {"resets": len(ev), "first": ev[:12], "lanes_affected": sorted({e[2] for e in ev})}
(W.HERE / f"reset_check{'_before_fix' if BEFORE else ''}.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({"zeroing_events": len(ev), "first": ev[:12], "lanes_affected": sorted({e[2] for e in ev})}))

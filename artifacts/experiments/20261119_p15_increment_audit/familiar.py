"""Coverage check on matched recorded training and held-out mining histories."""
import json

import numpy as np

from frozen import C, CV, D, EV, HERE, P15, S, SUB, TR, fit_readers, interval, sample

COHORTS = ("stone_1", "stone_2", "coal_1")


def count_ages(L):
    result = np.zeros_like(L["s_inv"], dtype=np.int16)
    off = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    for a, b in zip(off[:-1], off[1:]):
        t = np.arange(b - a)[:, None]
        changes = np.r_[np.ones_like(L["s_inv"][a:a+1], bool), L["s_inv"][a+1:b] != L["s_inv"][a:b-1]]
        result[a:b] = t - np.maximum.accumulate(np.where(changes, t, 0), axis=0)
    return result


def match(key, js, L, T, A, Ld, Td, Ad, keep):
    js = np.asarray(js)
    item, digit = key.split("_")
    n = int(digit)
    block, _, cell, tool = CV.MINING[item]
    col = CV.HUD[cell][1]
    good = keep[T["ep"]] & (T["t"] >= CV.P) & ~T["asleep"] & (T["action"] == CV.DO)
    good &= ~T["mob_on"] & (T["view"] == block) & (T["inv"][:, col] == n) & (T["true_inv"][:, col] == n + 1)
    if tool is not None:
        good &= T["inv"][:, tool] >= 1
    ts = np.flatnonzero(good)
    gs = T["g"][ts]
    dg = Td["g"][js]
    ages = np.array([8, 32, 96])
    category = np.stack([L["s_dir"][gs], L["s_light"][gs] < .5, T["action"][ts-1] == CV.DO,
                         np.searchsorted(ages, A[gs, col], side="right")], axis=-1)
    target = np.stack([Ld["s_dir"][dg], Ld["s_light"][dg] < .5, Td["action"][js-1] == CV.DO,
                       np.searchsorted(ages, Ad[dg, col], side="right")], axis=-1)
    links, used = [], set()
    for j, g, x in zip(js, dg, target):
        m = (category == x).all(-1)
        candidates = np.flatnonzero(m)
        candidates = np.array([k for k in candidates if T["ep"][ts[k]] not in used], dtype=int)
        if len(candidates):
            tg = gs[candidates]
            diff_view = (L["s_view"][tg] != Ld["s_view"][g]).mean(axis=(1, 2))
            diff_time = np.abs(np.log1p(T["t"][ts[candidates]]) - np.log1p(Td["t"][j]))
            diff_light = np.abs(L["s_light"][tg] - Ld["s_light"][g])
            score = diff_view + .10 * diff_time + diff_light
            index = candidates[score.argmin()]
            links.append((int(j), int(ts[index])))
            used.add(T["ep"][ts[index]])
    return links, cell, n


def main():
    ckpt = P15 / "run/ckpt_10.pt"
    model, cfg = CV.IF.load(ckpt)
    model.requires_grad_(False)
    EV.guard()
    readers = fit_readers(model, cfg)
    Lt = dict(np.load(S.LABELS / "s0_train_labels.npz"))
    Ld = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    train = D.load_split(cfg)["train"]
    mapping = {(e.shard, e.slot): n for n, e in enumerate(train)}
    indices = [mapping.get((sh,sl), -1) for sh,sl in zip(Lt["ep_shard"], Lt["ep_slot"])]
    keep = np.array(indices) >= 0
    offsets = D.frame_offsets(train)
    trace = np.memmap(P15 / "run/gaze.bin", dtype=C.TRACE, mode="r")
    seen = np.zeros(offsets[-1], dtype=np.int32)
    for part in range(0, len(trace), 500_000):
        ix = trace["target"][part:part+500_000]
        seen += np.bincount(ix[ix >=0], minlength=len(seen)).astype(np.int32)
    Tt, Td = CV.transitions(Lt), CV.transitions(Ld)
    At, Ad = count_ages(Lt), count_ages(Ld)
    old = json.loads((HERE / "FROZEN.json").read_text())
    paired = {k:match(k, old["cohorts"][k]["j"], Lt, Tt, At, Ld, Td, Ad, keep) for k in COHORTS}
    runs = []
    for i,L,T in [(0,Ld,Td),(1,Lt,Tt)]:
        episodes = sorted({int(T["ep"][link[i]]) for links,*_ in paired.values() for link in links})
        sub = SUB(L, episodes)
        local = {e:n for n,e in enumerate(episodes)}
        encoded = S.encode(model, sub, cfg)
        runs.append((sub,local,encoded))
    result = {"checkpoint_sha256":TR.file_sha256(ckpt),"cohorts":{}}
    for key,(links,cell,n) in paired.items():
        assert len(links) >= 36, (key, len(links))
        j = np.array(links)
        t_ep = Tt["ep"][j[:,1]]
        trace_rows = offsets[np.array(indices)[t_ep]] + Tt["t"][j[:,1]]
        times_seen = seen[trace_rows]
        assert times_seen.min() > 0
        dst = {"cases":int(len(links)), "matches":links, "train_exposure_counts":times_seen.tolist()}
        rates = []
        for i,label,T,(Ls,local,encoded) in zip(range(2),("dev","train"),(Td,Tt),runs):
            starts=[(local[int(e)],int(t)) for e,t in zip(T["ep"][j[:,i]],T["t"][j[:,i]])]
            out = sample(model,cfg,encoded,Ls,starts,cell,n,readers[cell],4,False)
            rates.append((out["digits"]==n+1).mean(1))
            dst[label] = {"next":float(rates[-1].mean()),"projection":float(out["projection"].mean()),
                          "copy":float((out["digits"]==n).mean())}
        dst["train_minus_dev_delta_ci95"]=interval(rates[1]-rates[0], Td["ep"][j[:,0]])
        result["cohorts"][key]=dst
        (HERE/"FAMILIAR.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(key,{k:v for k,v in dst.items() if k not in ("matches","train_exposure_counts")},flush=True)

if __name__=="__main__":
    main()

"""Matched-light exchanges of the inputs to the trained 100% Craftax eye, CPU only."""
import json
from importlib import import_module
from pathlib import Path
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from saccade import data as D, gaze_rollout as GR, model as M, train as T

HERE = Path(__file__).resolve().parent
E = import_module("artifacts.experiments.20261208_craftax_eye_only.train")
REF = import_module("artifacts.experiments.20261119_increment_localization.localize")
SEED, WARM, PER_BAND, BLOCK = 1210803, 96, 96, 8
CPU = torch.device("cpu")


def roots_for(eps):
    with np.load(T.ROOT / "artifacts/eda/s0/s0_dev_labels.npz") as z:
        order = {(int(s),int(l)):i for i,(s,l) in enumerate(zip(z["ep_shard"],z["ep_slot"]))}
        offsets = np.r_[0,np.cumsum(z["ep_T"]+1)]
        lighting = z["s_light"]
    gen = np.random.default_rng(SEED)
    buckets = [[],[]]
    for index in gen.permutation(len(eps)):
        ep = eps[index]
        row = order[ep.shard,ep.slot]
        times = np.arange(WARM,ep.T)
        if not len(times):
            continue
        light = lighting[offsets[row]+times]
        for band in sorted((0,1),key=lambda b:len(buckets[b])):
            mask = (light >= .5) == bool(band)
            if len(buckets[band]) < PER_BAND and mask.any():
                i = int(gen.choice(np.flatnonzero(mask)))
                buckets[band].append((int(index),int(times[i]),float(light[i]),ep.key))
                break
        if all(len(x)==PER_BAND for x in buckets):
            break
    assert all(len(x)==PER_BAND for x in buckets)
    rows = [row for bucket in buckets for row in sorted(bucket,key=lambda q:q[2])]
    assert len({q[-1] for q in rows})==len(rows)
    return rows


def capture(world, eps, batch, seed):
    n = len(batch)
    fixes = D.fixation_prior(np.random.default_rng(seed),(n,WARM+1))
    recs = [[(ep,i+1,t,*xy) for t,xy in zip(range(tick-WARM,tick+1),fixes[i],strict=True)]
            for i,(ep,tick,_,_) in enumerate(batch)]
    data = T.tensors(D.gather(eps,recs), CPU)
    assert data["valid"].all()
    first = data["first"].clone()
    first[:,0] = True
    obs = world.perception(data["frames"][:,:WARM],data["fixation"][:,:WARM])
    _, after = world.record.scan(world.record.input(obs.p),first[:,:WARM],world.record.zero(n))
    emb = world.belief.percept_embed(obs, after)
    tokens = world.belief.tokens(emb, *(data[k][:,:WARM] for k in ("reward","terminated","action")))
    out, _ = world.belief(tokens, world.belief.initial(n))
    p,v = world.perception.periphery(data["frames"][:,WARM:])
    return {"coarse":p, "lighting":v, "record":after[:,-1:].clone(), "belief":out[:,-1:].clone(),
            "action":data["prev_action"][:,WARM:]}


def run():
    torch.set_num_threads(2)
    cfg, world = E.load_world(CPU)
    for mixer in world.belief.mixers:
        mixer.forward = MethodType(REF.mamba3_cpu,mixer)
    ck = E.load(E.HERE / "run/train/eye_5000.pt")
    state = ck["eye"]
    assert ck["fingerprint"] == E.fingerprint(world)
    head = E.ARM.LookHead(2*world.denoiser.W)
    head.load_state_dict(state["candidate"])
    head.eval()
    del ck

    eps = D.load_split(cfg)["dev"]
    roots = roots_for(eps)
    n = len(roots)
    with torch.no_grad(),torch.autocast("cpu",torch.bfloat16):
        parts = []
        for j in range(0,n,4):
            parts.append(capture(world,eps,roots[j:j+4],SEED+93+j))
            if j%32==28:
                print("captured",j+4,flush=True)
        inputs = {k:torch.cat([part[k] for part in parts]) for k in parts[0]}
    del parts

    dev = world.denoiser
    signal = cfg["edm"]["shortcut"]["context_signal"]
    fraction = signal/dev.k_max
    code = torch.full((n,1),M.shortcut_code(signal,dev.k_max.bit_length()-1,dev.k_max),dtype=torch.long)
    generator = torch.Generator().manual_seed(SEED+811)
    noise = {k:(1-fraction)*torch.randn(inputs[k].shape,generator=generator) for k in ("coarse","lighting")}
    extractor = GR.Rollout(world,head,state["mean"],state["std"],torch.tensor(state["settings"]["temperature"]),
                           torch.ones(()),32,True)
    expected = None
    ids = torch.arange(n)
    bands = np.array([r[2] >= .5 for r in roots])
    light = np.array([r[2] for r in roots])
    shifts = (1,3,5)
    donors = [ids.unfold(0,BLOCK,BLOCK).roll(s,dims=1).flatten() for s in shifts]
    assert all(not (x==ids).any() and np.array_equal(bands,bands[x]) for x in donors)
    cases = {"identity":(), "coarse":("coarse",), "lighting":("lighting",), "record":("record",),
             "belief":("belief",), "action":("action",), "record_and_belief":("record","belief"),
             "all_except_lighting":("coarse","record","belief","action")}
    metrics = {}
    rng = np.random.default_rng(SEED+913)
    draws = rng.integers(n//BLOCK, size=(6000,n//BLOCK))
    def interval(values):
        values = values.reshape(-1,BLOCK).mean(1)
        return [float(values.mean()),*np.quantile(values[draws].mean(1),[.025,.975]).tolist()]
    def probabilities(changed, donor):
        pieces=[]
        for ii in ids.split(8):
            x = {k:value[donor[ii] if k in changed else ii] for k,value in inputs.items()}
            with torch.no_grad(),torch.autocast("cpu",torch.bfloat16):
                base = GR.physical_base(dev, fraction*x["coarse"]+noise["coarse"][ii],
                                        fraction*x["lighting"]+noise["lighting"][ii], x["record"], code[ii],x["action"])
                hidden = GR.current_tokens(dev,base,world.belief.memory(x["belief"]),extractor.rotary)
                feature = GR.take_windows(hidden, extractor.windows)
                with torch.autocast("cpu",enabled=False):
                    prob = GR.probabilities(head, feature, state["mean"], state["std"], extractor.temperature,
                                            extractor.mixture)
                pieces.append(prob)
        return torch.cat(pieces)
    expected = probabilities((),ids)
    for name,changed in cases.items():
        altered = torch.stack([probabilities(changed, donor) for donor in donors])
        tv = (.5*(altered-expected).abs().sum(-1)).numpy()
        flip = (altered.argmax(-1)!=expected.argmax(-1)).numpy().astype(float)
        if name=="identity":
            assert (tv==0).all()
        row = dict(tv=interval(tv.mean(0)), mode_changed=interval(flip.mean(0)),
                   median_tv=float(np.median(tv)),p90_tv=float(np.quantile(tv,.90)),
                   day_tv=float(tv[:,bands].mean()),night_tv=float(tv[:,~bands].mean()))
        if name=="action":
            changed_action=np.stack([(inputs["action"]!=inputs["action"][d]).squeeze(-1).numpy() for d in donors])
            assert (tv[~changed_action]==0).all()
            row.update(prior_action_changed=int(changed_action.sum()),pairs=int(changed_action.size),
                       tv_when_action_differs=float(tv[changed_action].mean()),
                       mode_changed_when_action_differs=float(flip[changed_action].mean()))
        metrics[name]=row
        print(name,row["tv"],row["mode_changed"],flush=True)
    lum = np.concatenate([abs(light-light[d]) for d in donors])
    result=dict(roots=roots,warm_uniform_steps=WARM,world=str(E.CRAFT_WORLD),world_sha256=E.fingerprint(world),
                candidate_version=int(state["version"]),pure_share=1,seed=SEED,matching_block=BLOCK,
                donor_offsets=shifts,absolute_lighting_difference={"mean":float(lum.mean()),"max":float(lum.max())},
                native_mean_max=float(expected.max(1).values.mean()),metrics=metrics)
    dest=HERE/"run/input_swaps_20261210.json"
    dest.write_text(json.dumps(result,indent=2)+"\n")
    return dest


if __name__=="__main__":
    start = perf_counter()
    print(run(),round(perf_counter()-start,2),flush=True)

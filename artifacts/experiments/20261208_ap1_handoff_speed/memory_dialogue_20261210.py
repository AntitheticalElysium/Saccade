"""Matched CPU interventions on the four-store world, current-frame gaze and subsequent belief."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import yaml

from saccade import chooser as C, data as D, gaze_credit as GC, gaze_rollout as GR, model as M, train as T
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
CPU = torch.device("cpu")
DRAWS = 2


def load():
    parity = import_module("artifacts.experiments.20261203_place_canonical.parity")
    ref = import_module("artifacts.experiments.20261119_increment_localization.localize")
    head_class = import_module("artifacts.experiments.20261207_ap1p4_joint_look.look").LookHead
    cfg = yaml.safe_load((EXPS/"20261205_ap1_canonical_preflight/shadow_candidate.yaml").read_text())
    world = M.M0(cfg)
    T.set_location(world,cfg)
    ck = torch.load(parity.WEIGHTS,map_location="cpu",mmap=True,weights_only=True)
    state = parity.mapped(ck["model"])
    for key,v in world.denoiser.place.location.state_dict().items():
        full = f"denoiser.place.location.{key}"
        if full in state:
            assert torch.equal(state[full],v)
        state[full] = v
    for key in ("harmoniser.log_sigma","harmoniser.mu"):
        state[key] = state[key][:4]
    world.load_state_dict({k:v for k,v in state.items() if not k.startswith("gaze_forecast.")})
    for mixer in world.belief.mixers:
        mixer.forward = MethodType(ref.mamba3_cpu,mixer)
    eye = torch.load(HERE/"run/warm.pt",map_location="cpu",weights_only=False,mmap=True)
    head = head_class(2*world.denoiser.W)
    head.load_state_dict(eye["candidate"])
    return world.eval(),cfg,head.eval(),eye


class Read(M.PlaceReads):
    def __init__(self, mem, values, fix):
        self.values = values
        super().__init__(mem,{s:mem.tokens(v,fix) for s,v in enumerate(values)})

    def look(self, fix):
        self.reads = {s:self.mem.tokens(v,fix) for s,v in enumerate(self.values)}


def policy(world,cfg,head,eye,p,v,record,belief,act,seed):
    den = world.denoiser
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc/den.k_max
    noisy = M.context_noise((p,v),tau,torch.Generator().manual_seed(seed))
    code = torch.full_like(act,M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max))
    base = GR.physical_base(den,*noisy,record,code,act)
    temp = torch.tensor(eye["settings"]["temperature"])
    extractor = GR.Rollout(world,head,eye["mean"],eye["std"],temp,torch.ones(()),32,False)
    physical = GR.current_tokens(den,base,belief,extractor.rotary)
    return GR.probabilities(head,GR.take_windows(physical,C.WIN),eye["mean"],eye["std"],temp,torch.tensor(.4))


def tv(a,b):
    return float((a-b).abs().sum()/2)


def choose_window(cell):
    candidates = np.flatnonzero((C.WIN.numpy()==cell).any(-1)&(C.WIN.numpy()<63).all(-1))
    center = candidates[C.WIN.numpy()[candidates,4]==cell]
    return int(center[0] if len(center) else candidates[0])


@torch.no_grad()
def run_case(world,cfg,head,eye,ep,entry,case,write_only=False):
    den,mem = world.denoiser,world.denoiser.place
    target = entry["target"]
    fixes = np.full((target+1,2),4,dtype=int)
    fixes[entry["source"]] = C.CENTRES[choose_window(entry["src"])].numpy()
    fixes[target] = C.CENTRES[choose_window(entry["dst"])].numpy()
    chunk = D.gather([ep],[[(0,1,t,*fixes[t]) for t in range(target+1)]],sensor=cfg["memory"]["sensor"])
    c = T.tensors(chunk,CPU)
    obs = world.perception(c["frames"],c["fixation"])
    rin,rs = world.record.scan(obs.p,c["first"],world.record.zero(1,CPU))
    tok = world.belief.tokens(world.belief.percept_embed(obs,rs),*(c[k] for k in ("reward","terminated","action")))
    y,carry = world.belief(tok[:,:2*target],world.belief.initial(1,CPU))
    prior = torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2]),1)
    b = world.belief.memory(prior)
    store = M.PlaceStream(mem,1,CPU)
    cache = den.new_cache()
    for t in range(target+1):
        sl = slice(t,t+1)
        fix = obs.fix[:,sl]
        store.read(c["position"][:,sl],c["ts"][:,sl],c["episode"][:,sl],fix)
        if t==target:
            break
        cache = M.context_pass(den,tuple(q[:,sl] for q in obs.parts()),c["prev_action"][:,sl],
                               (b[:,sl],rin[:,sl]),fix,cache,cfg,torch.Generator().manual_seed(120364+t),place=store)
    truthful = tuple(z[:,sl] for z in obs.parts())
    q = mem.location.phase(c["position"][:,sl])
    base = [mem.feature(s,q) @ st.W2_0.T for s,st in enumerate(mem.stores)]
    archive = {"full":Read(mem,store.values,fix),"empty":Read(mem,base,fix)}
    states = {"current":b[:,sl],"stale":b[:,max(0,t-16):max(0,t-16)+1]}
    action = c["prev_action"][:,sl]
    crop = fix
    if write_only:
        writes = {}
        for label,cond,values in (("intact",states["current"],store.values),("stale",states["stale"],store.values),
                                  ("empty",states["current"],base)):
            branch = store.fork()
            branch.values = values
            M.context_pass(den,truthful,action,(cond,rin[:,sl]),crop,cache,cfg,
                           torch.Generator().manual_seed(14501+case),place=branch)
            writes[label] = branch.pending[-1][0]
        return dict(case=case, episode=[ep.shard,ep.slot], target=t,
                    deltas={label:[[float((u-v).square().mean().sqrt()) for u,v in zip(ref,alt,strict=True)]
                                   for ref,alt in zip(writes["intact"],writes[label],strict=True)]
                            for label in ("stale","empty")})
    def next_belief(parts):
        pp,gg,vv = parts
        _,updated_record = world.record.scan(pp,c["first"][:,sl],rin[:,t])
        e = world.belief.percept_embed(M.Percept(pp,gg,vv,crop),updated_record)
        token = world.belief.tokens(e,*(c[k][:,sl] for k in ("reward","terminated","action")))
        return world.belief(token,carry)[0][:,1]
    out = dict(case=case, episode=[ep.shard,ep.slot], target=t, focal=entry["dst"], arms={})
    truth_eye = {k:policy(world,cfg,head,eye,truthful[0],truthful[2],rin[:,sl],m,action,433+case)
                 for k,m in states.items()}
    out["stale_factual_eye_tv"] = tv(*truth_eye.values())
    for draw in range(DRAWS):
        shared = 92351+17*case+draw
        branch_next,branch_eye = {},{}
        for st,condition in states.items():
            for name,reads in archive.items():
                mode = f"{st}_{name}"
                parts = M.sample(den,[q.shape[2:] for q in truthful],action,(condition,rin[:,sl]),crop,cache,cfg,
                                 torch.Generator().manual_seed(shared),place=reads)
                err = (parts[0]-truthful[0]).square().mean(-1)
                out["arms"].setdefault(mode,[]).append([float(err[0,0,entry["dst"]]),float(err[:,:,:63].mean())])
                if st=="current":
                    branch_next[name] = next_belief(parts)
                    branch_eye[name] = policy(world,cfg,head,eye,parts[0],parts[2],rin[:,sl],condition,action,433+case)
        out.setdefault("through_sample_belief_rms",[]).append(float((branch_next["full"]-branch_next["empty"]).square().mean().sqrt()))
        out.setdefault("through_sample_eye_tv",[]).append(tv(*branch_eye.values()))
    return out


def summary(rows):
    x = {k:np.array([r["arms"][k] for r in rows]).mean(1) for k in rows[0]["arms"]}
    ids = np.random.default_rng(19283).integers(len(rows),size=(5000,len(rows)))
    def mean(a):
        return [float(a.mean()),*np.quantile(a[ids].mean(1),[.025,.975]).tolist()]
    def paired(a,b):
        return dict(mse_a=a.mean(0).tolist(),mse_b=b.mean(0).tolist(),paired_MSE=[mean(v) for v in (b-a).T])
    return dict(episodes=len(rows),draws=DRAWS,
                empty_vs_full_current=paired(x["current_full"],x["current_empty"]),
                empty_vs_full_stale=paired(x["stale_full"],x["stale_empty"]),
                stale_vs_current_full=paired(x["current_full"],x["stale_full"]),
                stale_vs_current_empty=paired(x["current_empty"],x["stale_empty"]),
                interaction=[mean(v) for v in ((x["current_empty"]-x["current_full"])-(x["stale_empty"]-x["stale_full"])).T],
                **{k:mean(np.array([np.mean(r[k]) for r in rows])) for k in
                   ("through_sample_belief_rms","through_sample_eye_tv","stale_factual_eye_tv")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    world,cfg,head,eye=load()
    with np.load(S.LABELS/"s0_dev_labels.npz") as z:
        ids = np.sort(np.random.default_rng(120204).choice(np.flatnonzero(z["ep_T"]>=256),48,replace=False))
        eps = [D.Episode(int(z["ep_shard"][i]),int(z["ep_slot"][i]),int(z["ep_T"][i]),"") for i in ids]
    bank=json.loads((EXPS/"20261203_fine_memory_danger/run/spatial_rows.json").read_text())
    chosen=np.random.default_rng(20261210).permutation(len(bank))[:8 if args.write_only else 24]
    assert len({bank[i]["ep"] for i in chosen})==len(chosen)
    rows=[]
    for n in chosen:
        case=bank[n]
        rows.append(run_case(world,cfg,head,eye,eps[case["ep"]],case,int(n),args.write_only))
        print("completed",len(rows),flush=True)
    if args.write_only:
        result = {label:np.asarray([r["deltas"][label] for r in rows]).mean(0).tolist()
                  for label in ("stale","empty")}
    else:
        result = summary(rows)
    output = dict(rows=rows, summary=result, checkpoint=str(EXPS/"20261202_t3_shared_stores/run/main/model_3000.pt"),
                  eye=str(HERE/"run/warm.pt"), ratio=.4)
    filename = "memory_write_20261210.json" if args.write_only else "memory_dialogue_20261210.json"
    (HERE/"run"/filename).write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output["summary"]),flush=True)


if __name__=="__main__":
    main()

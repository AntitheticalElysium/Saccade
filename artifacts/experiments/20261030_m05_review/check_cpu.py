"""Read-only M0.5 audit checks, no world-model training or production outputs."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch

E = importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.evaluate")
F = importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.finetune")
I = E.IN
OUT = Path(__file__).resolve().parent
torch.set_num_threads(6)
res = {}


def save():
    (OUT / "cpu_checks.json").write_text(json.dumps(res, indent=2) + "\n")


# A generated-token-dependent mask must not silently change the primary population.
n = 100
oc = {"use": np.ones(n,bool), "read_ok": np.r_[np.ones(10,bool),np.zeros(90,bool)],
      "unreadable": np.r_[np.zeros(10,bool),np.ones(90,bool)], "start": np.zeros(n,int),
      "end": np.ones(n,int), "recorded": np.ones(n,bool),
      "success": np.r_[np.ones(10,bool),np.zeros(90,bool)], "copy": np.zeros(n,bool),
      "real_ok":np.ones(n,bool),"real_correct":np.ones(n,bool),
      "coherence_ok":np.ones(n,bool),"coherent":np.ones(n,bool)}
s = E.summarise(oc,np.arange(n),"drink")["appearance"]
res["generated_support_censoring"] = {"eligible":n,"verified_successes":10,
    "unknown_generated_samples":90,"reported_success":s["success"],
    "reported_unreadable_share":s["unreadable_share"],"verified_success_fraction_of_eligible":.1}
oc_cal={**oc,"recorded":np.r_[np.ones(10,bool),np.zeros(90,bool)]}
cal=E.summarise(oc_cal,np.arange(n),"sapling")["all"]
res["recorded_rate_selected_by_generator"]={"fixed_recorded_rate":.1,"reported_recorded_rate":cal["recorded"]["est"]}
save()

# Perception is checked on GPU: its current implementation explicitly moves frames to CUDA.
L = E.S.first_episodes(dict(np.load(E.EV.ROOT / "artifacts/eda/s0/s0_dev_labels.npz")),1)
tmax = int(L["ep_T"][0])+1
enc = [{"fix":torch.tensor([[7,2]]*tmax),"p":torch.zeros(tmax,81,16)}]
rows = [(0,1,5),(0,3,5)]
info = E.EV.row_info("drink",rows,L)
res["perception_nonconsecutive"]={"status":"GPU-only; bounded test in check_gpu.py"}
save()

# Health can take outcomes beyond {start, start-2}; a real-token check must use the actual value.
Ldv=dict(np.load(E.EV.ROOT/"artifacts/eda/s0/s0_dev_labels.npz"))
dummy=[{"p":range(int(t)+1)} for t in Ldv["ep_T"]]
ctx=E.FC.contexts(Ldv,dummy,np.random.default_rng(2029))
so=np.r_[0,np.cumsum(Ldv["ep_T"]+1)]
res["health_real_reference"]={}
for kind in ("adjacent","risky"):
    rr=ctx[kind][:1000]
    gi=np.array([so[r[0]]+r[1] for r in rr])
    actual=Ldv['s_body'][gi,0].clip(min=0)
    start=np.array([r[3] for r in rr]);end=np.array([r[4] for r in rr])
    inferred=np.where(actual==end,end,start)
    bad=inferred!=actual
    res["health_real_reference"][kind]={"rows":len(rr),"actual_real_values_misrepresented":int(bad.sum()),
        "example":({"start":int(start[bad][0]),"event_end":int(end[bad][0]),"actual":int(actual[bad][0]),
                    "code_reference":int(inferred[bad][0])} if bad.any() else None)}
save()

# Verify the current per-centre reader interface, independently of classifier fitting.
class AlwaysOne(torch.nn.Module):
    def forward(self,x):
        return torch.stack([torch.zeros(len(x),device=x.device),torch.ones(len(x),device=x.device)],-1)

olddev = I.DEV
I.DEV = torch.device("cpu")
rd = {"g":{("drink",65):{"net":AlwaysOne(),"classes":np.array([0,1]),"qualified":True,
                             "support":{(0,1):(torch.ones(64),1.)}}}}
values,ok = E.read_glimpse(rd,"drink",torch.ones(2,9,64),np.array([4,4]),np.array([65,65]),
                         np.array([0,0]),np.array([1,1]),np.ones(2,bool))
I.DEV = olddev
assert (values==1).all() and ok.all()
res["per_centre_reader_interface"] = {"values":values.tolist(),"read_ok":ok.tolist()}
save()

# Match actual stream records and RNGs while checking every Q=1 override.
ck = torch.load(F.BASE,map_location="cpu",weights_only=False,mmap=True)
cached=torch.load(E.EV.ROOT/'artifacts/experiments/20261028_saccade_p1_dissection/real_dev.pt',
                  map_location='cpu',weights_only=False,mmap=True)
cc=E.CAT.contexts(Ldv,cached,np.random.default_rng(2031))[0]['drink']
by_ep={}
for r in cc:
    if (E.M.window(cached[r[0]]['fix'][r[1]])==65).any():
        by_ep.setdefault(r[0],[]).append(r)
ee,rr=next((e,rs) for e,rs in by_ep.items() if len(rs)>=2 and abs(rs[0][1]-rs[-1][1])>1)
pr=[rr[0],rr[-1]]
model=E.M.M0(ck['cfg']).eval().requires_grad_(False)
model.load_state_dict(ck['model'])
old_dev=E.DEV;E.DEV=torch.device('cpu')
pc=E.perception(model,ck['cfg'],Ldv,pr,E.EV.row_info('drink',pr,Ldv),cached)
E.DEV=old_dev
assert pc is not None and all(np.isfinite(v).all() for v in pc.values())
res['perception_nonconsecutive']={'backend':'CPU','episode':ee,'times':[int(r[1]) for r in pr],
                                'finite':True,'rec_cell':pc['rec_cell'].tolist(),'tsp_cell':pc['tsp_cell'].tolist()}
del model,cached
save()
split = E.D.load_split(ck["cfg"])
off = E.D.frame_offsets(split["train"])
place = np.load(F.PLACE)
independent = F.place_all(split)
assert np.array_equal(place,independent)
assert np.all(place[off[:-1]]==-1)
a = F.FT2.GuidedStreams(split["train"],16,8,1,targets_offsets=off)
b = F.FT2.GuidedStreams(split["train"],16,8,1,targets_offsets=off,place=place)
for x in (a,b):x.load_state(copy.deepcopy(ck["streams"]))
oldgather = E.D.gather
E.D.gather = lambda episodes,recs,offsets:recs
try:
    total = attempts = changed = 0
    for _ in range(4):
        ar,br = a.next(256),b.next(256)
        assert a.rng.bit_generator.state==b.rng.bit_generator.state
        for aa,bb in zip(ar,br):
            for r,q in zip(aa[8:],bb[8:]):
                assert r[:3]==q[:3]
                total+=1;changed+=r[3:]!=q[3:]
                e,_,t=r[:3]
                target=place[off[e]+t]
                if target[0]>=0:
                    attempts+=1
                    assert tuple(q[3:])==tuple(target)
                else:
                    assert r==q
    restored=F.FT2.GuidedStreams(split["train"],16,8,1,targets_offsets=off,place=place)
    restored.load_state(copy.deepcopy(b.state()))
    assert restored.next(256)==b.next(256)
    res["q1_streams"]={"records":total,"eligible_attempts":attempts,"fixations_changed":changed,
                       "every_attempt_placed":True,"same_episode_order_and_rng":True,"resume_matches":True,
                       "cached_place_matches_rebuilt":True}
finally:
    E.D.gather=oldgather
save()
print(json.dumps(res,indent=2),flush=True)

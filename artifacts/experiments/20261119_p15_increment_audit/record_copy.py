"""Replay DO/NOOP controls, then test attenuating a cell's older record at inference."""
import argparse
import json

import numpy as np
import torch
from craftax.craftax_classic.constants import Action

from frozen import CV, D, DEV, EV, HERE, M, P15, S, SEED, SUB, TR, fit_readers, interval
import importlib

S2 = importlib.import_module("artifacts.experiments.20261119_s2.s2")
COHORTS = {
    "stone_2": ("stone", 2), "stone_1": ("stone", 1),
    "wood_unlock": ("wood", 0), "coal_1": ("coal", 1),
}
ACTIONS = (Action.DO.value, Action.NOOP.value)
ARMS = {"native": (1., False), "target_075": (.75, False),
        "target_050": (.5, False), "sham_050": (.5, True)}
P, DRAWS = CV.P, 8


def make_bank():
    import jax
    import jax.numpy as jnp

    assert jax.default_backend() == "cpu"
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    T = CV.transitions(labels)
    _, _, _, step, render = D.RP.env_and_render()
    source = json.loads((HERE / "FROZEN.json").read_text())
    bank = {}
    for cohort, (item, count) in COHORTS.items():
        before, after, _, _ = CV.MINING[item]
        good, rejected = [], []
        for j in source["cohorts"][cohort]["j"]:
            e, t = int(T["ep"][j]), int(T["t"][j])
            shard, slot = int(labels["ep_shard"][e]), int(labels["ep_slot"][e])
            state = D.RP.advance_to(shard, slot, t-1)
            data = D.RP.episode_fields(shard, slot)
            exact_before = np.array_equal(np.asarray(render(state)), data["observations"][t-1].numpy())
            key = D.RP._slot_keys(shard, slot)[1][t-1]
            do, noop = [step(key, state, jnp.asarray(a, jnp.int32))[1] for a in ACTIONS]
            exact_after = np.array_equal(np.asarray(render(do)), data["observations"][t].numpy())
            fac = np.asarray(state.player_position).astype(int) + CV.IF.DIRS[int(labels["s_dir"][T["g"][j]])]
            checks = {
                "prefix": exact_before, "recorded_successor": exact_after,
                "DO_adds_one": int(getattr(do.inventory, item)) == count + 1,
                "NOOP_keeps_count": int(getattr(noop.inventory, item)) == count,
                "DO_clears": int(do.map[tuple(fac)]) == after,
                "NOOP_keeps_block": int(noop.map[tuple(fac)]) == before,
            }
            if all(checks.values()):
                good.append(j)
            else:
                rejected.append({"j": j, "failed": [k for k,v in checks.items() if not v]})
        bank[cohort] = {"j": good, "excluded": rejected}
        print(cohort, len(good), len(rejected), flush=True)
    (HERE / "RECORD_BANK.json").write_text(json.dumps(bank, indent=2) + "\n")


def actions_and_belief(model, enc, pairs):
    """Re-run the factual prefix and change just its last action, on both branches."""
    pred, errors = [], []
    for e, t in pairs:
        en = enc[e]
        per = M.Percept(*(en[k][:t].to(DEV).float()[None] for k in ("p", "g", "v")), en["fix"][:t].to(DEV)[None])
        emb = S.embed(model, per, S.history(model, per.p, chunk=128)[0])
        act = en["action"][:t].to(DEV).repeat(2,1)
        assert int(act[0,-1]) == ACTIONS[0]
        act[:, -1] = torch.as_tensor(ACTIONS, device=DEV)
        x = model.belief.tokens(emb.expand(2,-1,-1), en["reward"][:t].to(DEV).expand(2,-1),
                                en["terminated"][:t].to(DEV).expand(2,-1), act)
        y, _ = model.belief(x, model.belief.initial(2, DEV))
        err = (y[0,-1].float()-en["bp"][t].to(DEV).float()).square().mean().sqrt().item()
        assert err < .1, (e,t,err)
        errors.append(err)
        pred.append(y[:,-1])
    return torch.stack(pred), errors


def direct_record_states(model, enc, pairs, cell):
    full = S.window(model, enc, pairs, P)
    clips = []
    for e,t in pairs:
        for f in range(t-P,t+1):
            p = enc[e]["p"][max(0,f-P):f]
            clips.append(torch.cat([p.new_zeros(P-len(p), *p.shape[1:]), p]))
    clips = torch.stack(clips).to(DEV).float()
    candidates = [cell] + [c for c in (68,69,70,71) if c != cell]
    shape = (len(clips),len(candidates),model.record.dim)
    recent = model.record.scan(clips[:,:,candidates], torch.zeros(len(clips),P,device=DEV,dtype=torch.bool),
                               torch.zeros(shape,device=DEV))[1][:, -1]
    recent = recent.reshape(len(pairs),P+1,len(candidates),-1)
    older = full[:,:,candidates] - recent
    norms = older.square().sum((1,3)).sqrt()
    distance = (norms[:,1:].clamp_min(1e-6).log()-norms[:,:1].clamp_min(1e-6).log()).abs()
    sham = distance.argmin(1) + 1
    return full, older, candidates, sham


def perturb(full, older, candidates, sham, alpha, use_sham):
    result = full.clone()
    rows = torch.arange(len(full),device=DEV)
    ids = sham if use_sham else torch.zeros_like(sham)
    cells = torch.as_tensor(candidates, device=DEV)[ids]
    result[rows,:,cells] -= (1-alpha)*older[rows,:,ids]
    return result


def paired_metrics(readings, eps):
    native, sham = readings["native"], readings["sham_050"]
    relative = {}
    for arm, r in readings.items():
        relative[arm] = {
            "DO_increment": interval(r["increment"][:,0].mean(1)-native["increment"][:,0].mean(1),eps),
            "NOOP_increment": interval(r["increment"][:,1].mean(1)-native["increment"][:,1].mean(1),eps),
            "NOOP_any_change": interval(r["changed"][:,1].mean(1)-native["changed"][:,1].mean(1),eps),
            "DO_block_cleared": interval(r["clear"][:,0].mean(1)-native["clear"][:,0].mean(1),eps),
            "DO_increment_vs_sham": interval(r["increment"][:,0].mean(1)-sham["increment"][:,0].mean(1),eps),
        }
    return relative


@torch.no_grad()
def run_cohort(model, cfg, enc, pairs, js, T, item, count, digit_reader, s2, n):
    den, bel = model.denoiser, model.belief
    _, background, cell, _ = CV.MINING[item]
    view = S2.HUD.index(item)
    readings = {arm:{k:[] for k in ("increment","changed","clear","reader2_increment")} for arm in ARMS}
    errors, effect = [], {arm:[] for arm in ARMS}
    for start in range(0,len(pairs),n):
        starts = pairs[start:start+n]
        jj = js[start:start+n]
        face = torch.as_tensor(T["cell"][jj],device=DEV).repeat_interleave(DRAWS)
        take = lambda k,dt: torch.stack([enc[e][k][t+dt] for e,t in starts]).to(DEV)
        rep = lambda x: x.repeat_interleave(DRAWS,0)
        full, older, candidates, sham = direct_record_states(model,enc,starts,cell)
        for dt,num in ((-1,count),(0,count+1)):
            pp,vv = (take(key,dt).float() for key in ("p","v"))
            clean = digit_reader(torch.cat([pp[:,cell],vv],-1))["y"].argmax(-1)
            assert (clean==num).all(), (item, dt, clean.tolist())
        with TR.autocast(DEV,cfg):
            bp, err = actions_and_belief(model,enc,starts)
            errors.extend(err)
            rows = torch.arange(len(full), device=DEV)
            sham_cells = torch.as_tensor(candidates, device=DEV)[sham]
            for arm,(scale,use_sham) in ARMS.items():
                rin = perturb(full,older,candidates,sham,scale,use_sham)
                site = sham_cells if use_sham else torch.full_like(sham_cells, cell)
                original_input = den.record_read(full[rows,-1,site]).float()
                change = (den.record_read(rin[rows,-1,site]).float()-original_input).norm(dim=-1)
                effect[arm].extend(change.cpu().tolist())
                rng = torch.Generator(device=DEV).manual_seed(SEED+start)
                cache = den.new_cache()
                for step in range(P):
                    dt = step-P
                    x = tuple(rep(take(k,dt).float())[:,None] for k in ("p","g","v"))
                    m = rep(bel.memory(take("bp",dt).float()))[:,None]
                    cache = M.context_pass(den,x,rep(take("prev_action",dt))[:,None],(m,rep(rin[:,step])[:,None]),
                                           rep(take("fix",dt))[:,None],cache,cfg,rng)
                state = rng.get_state()
                shape = [tuple(enc[0][k].shape[1:]) for k in ("p","g","v")]
                cells = rep(take("fix",0))[:,None]
                for member,action in enumerate(ACTIONS):
                    rng.set_state(state)
                    act = torch.full((len(face),1),action,device=DEV,dtype=torch.long)
                    parts=(rep(bel.memory(bp[:,member]))[:,None],rep(rin[:,-1])[:,None])
                    p, _, v = M.sample(den,shape,act,parts,cells,cache,cfg,rng)
                    p,v = p[:,0].float(),v[:,0].float()
                    digit = digit_reader(torch.cat([p[:,cell],v],-1))["y"].argmax(-1)
                    second = s2["hud"](S2.hud_x(p,v).half())["hud"].reshape(-1,16,10).argmax(-1)[:,view]
                    terr = s2["kind"](torch.cat([p[torch.arange(len(p),device=DEV),face],v],-1).half())
                    clear = (terr["terr"].argmax(-1)==background)&(terr["kind"].argmax(-1)==0)
                    for k,x in (("increment",digit==count+1),("changed",digit!=count),("clear",clear),
                                ("reader2_increment",second==count+1)):
                        readings[arm][k].append(x.cpu().numpy().reshape(len(starts),DRAWS))
    for r in readings.values():
        for k,x in r.items():
            r[k] = np.stack([np.concatenate(x[i::2]) for i in range(2)],axis=1)
    eps=T["ep"][js]
    return {"rates_DO_NOOP":{a:{k:x.mean((0,2)).tolist() for k,x in r.items()} for a,r in readings.items()},
            "paired_deltas_and_ci95":paired_metrics(readings,eps),"replayed_DO_belief_rms_max":max(errors),
            "edited_record_projected_change_median":{k:float(np.median(x)) for k,x in effect.items()},
            "episodes":int(len(np.unique(eps))),"histories":len(js),"futures_per_action_condition":len(js)*DRAWS}


def run(batch):
    ckpt = P15 / "run/ckpt_10.pt"
    model,cfg = CV.IF.load(ckpt)
    model.requires_grad_(False)
    assert cfg["edm"]["sampler"]["steps"] == 4
    EV.guard()
    labels=dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    T=CV.transitions(labels)
    bank=json.loads((HERE / "RECORD_BANK.json").read_text())
    eps=sorted({int(T["ep"][j]) for r in bank.values() for j in r["j"]})
    local={e:i for i,e in enumerate(eps)}
    sub=SUB(labels,eps)
    digit=fit_readers(model,cfg)
    s2=S2.load_readers(model,cfg)
    enc=S.encode(model,sub,cfg)
    out={"checkpoint_sha256":TR.file_sha256(ckpt),"cohorts":{}}
    for k,(item,count) in COHORTS.items():
        js=np.array(bank[k]["j"])
        assert len(js)>=36, (k,len(js))
        pairs=[(local[int(T["ep"][j])],int(T["t"][j])) for j in js]
        out["cohorts"][k]=run_cohort(model,cfg,enc,pairs,js,T,item,count,digit[CV.MINING[item][2]],s2,batch)
        print(k,json.dumps(out["cohorts"][k]),flush=True)
        (HERE / "RECORD_DIAGNOSTIC.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("bank","run"))
    ap.add_argument("--batch",type=int,default=8)
    args=ap.parse_args()
    if args.stage=="bank":
        make_bank()
    else:
        run(args.batch)

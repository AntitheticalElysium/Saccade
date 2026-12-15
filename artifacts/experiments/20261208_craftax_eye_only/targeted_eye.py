"""Replay historically fine-only mobs and the established inventory cases with the new eye."""
from dataclasses import asdict, dataclass
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import chooser as C, data as D, gaze_credit as GC, gaze_rollout as GR, model as M, train as T
from saccade.eval import s1 as S
from . import evaluate as V, train as E
from .gaze_value import BLUR

HERE = Path(__file__).resolve().parent
OUT = HERE / "run/eval"
FZ = importlib.import_module("artifacts.experiments.20261119_p15_increment_audit.frozen")
CV = FZ.CV
KINDS = ("zombies", "cows", "skeletons", "arrows")
ITEMS = (68, 69, 70, 71)
CENTRES = C.CENTRES.numpy()
WIN = C.WIN.numpy()
ARMS = ("uniform_sharp", "eye_sharp", "uniform_coarse", "eye_coarse", "forced_sharp", "forced_coarse")
METRICS = ("correct", "target_logp", "visual_logp", "reward_logp", "continuation_logp")
HISTORY = 119


@dataclass(frozen=True)
class Case:
    cohort: str
    source: int
    episode: int
    current_cell: int
    next_cell: int
    wanted: int
    previous: int
    qualified: tuple


def kind_grid(labels):
    out = np.zeros((len(labels["s_pos"]), 63), dtype=np.int8)
    for code, kind in enumerate(KINDS, 1):
        pos = labels[f"s_{kind}_p"].astype(int) - labels["s_pos"][:, None] + (3, 4)
        r, c = np.moveaxis(pos, -1, 0)
        live = labels[f"s_{kind}_m"] & (r >= 0) & (r < 7) & (c >= 0) & (c < 9)
        d, j = np.nonzero(live)
        out[d, 9*r[d, j]+c[d, j]] = code
    return out


def closest(cell, options=None):
    r, c = divmod(cell, 9)
    good = np.any(WIN == cell, axis=1)
    if options is not None:
        good &= options
    dist = np.abs(CENTRES - (r, c)).sum(1)
    return int(np.where(good, dist, 100).argmin())


def previous_cases(labels):
    offset = np.r_[0, np.cumsum(labels["ep_T"]+1)]
    ids = {(int(sh), int(sl)): e for e, (sh, sl) in enumerate(zip(labels["ep_shard"], labels["ep_slot"]))}
    cases = []

    def add(cohort, e, t, cell, kind, quality):
        a = offset[e]+t
        if t < 8 or t >= labels["ep_T"][e]:
            raise ValueError((e, t))
        name = KINDS[kind-1]
        old = labels[f"s_{name}_p"][a] - labels["s_pos"][a] + (3, 4)
        slot = labels[f"s_{name}_m"][a] & ((old == divmod(cell, 9)).all(-1))
        # Some original S1 cases identify only a cell on the old renderer. Keep their
        # acquisition score distinct if the simulator cannot link the target instance.
        later = labels[f"s_{name}_p"][a+1, slot] - labels["s_pos"][a+1] + (3, 4)
        if len(later):
            live = labels[f"s_{name}_m"][a+1, slot]
            visible = live & (later[:,0] >= 0) & (later[:,0] < 7) & (later[:,1] >= 0) & (later[:,1] < 9)
            nxt = int(np.dot(later[visible][0], (9,1))) if visible.any() else -1
        else:
            nxt = -1
        cases.append(Case(cohort, int(t), int(e), int(cell), nxt, int(kind), int(kind), tuple(np.flatnonzero(quality).tolist())))

    older = HERE.parent / "20261102_foveal_information"
    meta = dict(np.load(older / "paired_meta.npz"))
    q = np.load(older / "paired_qualification.npz")["conditional"]
    dark = labels["s_light"][offset[meta["episode"]]+meta["t"]] < .5
    for j in np.flatnonzero(dark & q.any(1)):
        add("original_f15", meta["episode"][j], meta["t"][j], meta["cell"][j], meta["truth"][j], q[j])
    assert sum(x.cohort == "original_f15" for x in cases) == 7

    old16 = importlib.import_module("artifacts.experiments.20261120_p16.readings")
    src = np.load(HERE.parent / "20261120_p16/readings_record/content_p16.npz")
    wanted = set(src["n"][src["fine_shows"] & ~src["coarse_t1_shows"]].tolist())
    units = old16.units(labels)
    k = 0
    for e in sorted({x[0] for x in units}):
        for _, t, kind, i, j, _ in (x for x in units if x[0] == e):
            d = labels["s_pos"][offset[e]+t] - labels["s_pos"][offset[e]+t-1]
            coords = [(r,c) for r in range(i-int(d[0])-1, i-int(d[0])+2)
                      for c in range(j-int(d[1])-1,j-int(d[1])+2) if 0 <= r < 7 and 0 <= c < 9]
            if not coords:
                continue
            if k in wanted:
                add("original_p16", e, t-1, i*9+j, kind, (CENTRES == (i,j)).all(-1))
            k += 1
    assert sum(x.cohort == "original_p16" for x in cases) == 3

    additional = OUT / "near_recovered.json"
    if additional.exists():
        grid = kind_grid(labels)
        visited = set()
        for row in json.loads(additional.read_text()):
            e, t, cell = ids[row["shard"], row["slot"]], row["t"], row["cell"]
            if (e,t) in visited:
                continue
            visited.add((e,t))
            kind = int(grid[offset[e]+t, cell])
            assert kind in (1, 3)
            add("original_near", e, t, cell, kind, np.arange(49) == row["window"])
        assert len(visited) == 8
    return cases


def inventory_cases(labels):
    tr = CV.transitions(labels)
    judge = importlib.import_module("artifacts.experiments.20261206_steering_culprit.craftax")
    bank = FZ.prepare_bank(labels, tr) | judge.negatives(tr)
    cases = []
    for name, (rows, cell, _) in bank.items():
        col = CV.HUD[cell][1]
        cases.extend(Case(name, int(tr["t"][j]-1), int(tr["ep"][j]), cell, cell,
                          int(tr["true_inv"][j,col]), int(tr["inv"][j,col]), ()) for j in rows)
    return cases


class Readers:
    def __init__(self, world, cfg):
        train = dict(np.load(S.LABELS / "s0_train400_labels.npz"))
        eps = S.episodes(train)
        offsets = np.r_[0, np.cumsum(train["ep_T"]+1)]
        rng = np.random.default_rng(14062)
        s = train["s_inv"].clip(0, 9)
        targets = {}
        for cell in ITEMS:
            ix = CV.HUD[cell][1]
            chosen = []
            for digit in range(10):
                idx = np.flatnonzero(s[:,ix] == digit)
                if len(idx):
                    chosen.extend(rng.choice(idx, min(len(idx), 200), replace=False))
            chosen = np.array(chosen)
            targets[cell] = (chosen, np.full(len(chosen),cell), s[chosen,ix])
        grid = kind_grid(train)
        ids, locations, kinds = [], [], []
        for kind in range(5):
            for mask in (train["s_light"]<.5, train["s_light"]>=.5):
                src, loc = np.nonzero((grid == kind) & mask[:,None])
                idx = rng.choice(len(src), min(1200,len(src)), replace=False)
                ids.extend(src[idx]); locations.extend(loc[idx]); kinds.extend([kind]*len(idx))
        targets["mob"] = tuple(map(np.array, (ids,locations,kinds)))
        device = next(world.parameters()).device
        self.nets = {}
        for group, (rows, cells, truth) in targets.items():
            points = np.searchsorted(offsets, rows, side="right")-1
            order = np.argsort(points)
            frames = []
            for ep_id in np.unique(points):
                at = order[points[order] == ep_id]
                ep = eps[ep_id]
                q = torch.as_tensor(rows[at]-offsets[ep_id])
                frames.append(D.episode_fields(ep)["observations"][q])
            frames = torch.cat(frames)
            torch_cell = torch.as_tensor(cells[order],device=device)
            slot = torch.as_tensor([closest(int(c)) for c in cells[order]], device=device)
            xs = [[], []]
            with torch.no_grad(), T.autocast(device, cfg):
                for x, loc, window in zip(frames.split(64), torch_cell.split(64), slot.split(64)):
                    fix = C.CENTRES.to(device)[window]
                    obs = world.perception(x.to(device), fix)
                    idx = torch.arange(len(x), device=device)
                    xs[0].append(torch.cat((obs.p[idx,loc],obs.v), -1).float())
                    if group == "mob":
                        fine_loc = (M.window(fix) == loc[:,None]).long().argmax(-1)
                        xs[1].append(torch.cat((obs.g[idx,fine_loc],obs.v), -1).float())
            y = torch.as_tensor(truth[order], device=device).long()
            for i, v in enumerate(xs):
                if v:
                    self.nets[group,i] = self.fit(torch.cat(v),y,5 if group == "mob" else 10)

    @staticmethod
    def fit(x,y, classes):
        torch.manual_seed(61803)
        scale = x.std(0).clamp_min(.03)
        mean = x.mean(0)
        data = (x-mean)/scale
        net = nn.Sequential(nn.Linear(x.shape[-1],64),nn.GELU(),nn.Linear(64,classes)).to(x.device)
        opt = torch.optim.AdamW(net.parameters(),lr=.003)
        for _ in range(430):
            at = torch.randint(len(x),(384,),device=x.device)
            loss = F.cross_entropy(net(data[at]),y[at])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return net.eval().requires_grad_(False), mean, scale

    def read(self, group, fine, features):
        net, mean, scale = self.nets[group,int(fine)]
        with torch.autocast(features.device.type, enabled=False):
            return net((features.float()-mean)/scale).log_softmax(-1)


@torch.no_grad()
def evaluate(world,cfg,head,state,eps,cases,readers,draws,seed):
    n = len(cases)
    device = next(world.parameters()).device
    rng = np.random.default_rng(seed)
    fix = D.fixation_prior(rng,(n,HISTORY+2))
    data = T.tensors(D.gather(eps, [
        [None if t < 0 else (k.episode, i+1, t, *xy)
         for t,xy in zip(range(k.source-HISTORY,k.source+2),fix[i])]
        for i,k in enumerate(cases)]), device)
    prefix = min(8, min(q.source for q in cases))
    assert data["valid"][:,HISTORY-prefix:].all()
    data["first"][:,0] |= data["valid"][:,0]
    frame, fx = data["frames"], data["fixation"]
    parts = []
    for f,z in zip(frame.flatten(0,1).split(16),fx.flatten(0,1).split(16)):
        parts.append(world.perception(f,z).parts())
    p,g,v = (torch.cat(z).unflatten(0,(n,HISTORY+2)) for z in zip(*parts))
    rin, record = world.record.scan(world.record.input(p),data["first"],world.record.zero(n, device))
    past, current = slice(HISTORY-prefix,HISTORY), slice(HISTORY,HISTORY+1)
    history = slice(None,HISTORY)
    em = world.belief.percept_embed(M.Percept(p[:,history],g[:,history],v[:,history],fx[:,history]),record[:,history])
    toks = world.belief.tokens(em,*(data[k][:,history] for k in ("reward","terminated","action")))
    seq = data["first"][:,history].long().cumsum(1).repeat_interleave(2,1)
    y, carry = world.belief(toks,world.belief.initial(n,device),seq)
    beliefs = torch.cat([torch.zeros_like(y[:,:1]), y[:,1::2]],1)
    d = world.denoiser
    context = cfg["edm"]["shortcut"]["context_signal"]
    tau = context / d.k_max
    code = torch.full_like(data["prev_action"],M.shortcut_code(context,d.k_max.bit_length()-1,d.k_max))
    generator = torch.Generator(device=device).manual_seed(seed+1)
    physical = M.context_noise((p[:,current],v[:,current]),tau,generator)
    memory = world.belief.memory(beliefs[:,current])
    base = GR.physical_base(d,*physical,rin[:,current],code[:,current],data["prev_action"][:,current])
    roller = GR.Rollout(world,head,state["mean"],state["std"],
                        torch.tensor(state["settings"]["temperature"],device=device),
                        torch.ones((),device=device),32,True)
    features = GR.take_windows(GR.current_tokens(d,base,memory,roller.rotary),roller.windows)
    with torch.autocast(device.type,enabled=False):
        prob = GR.probabilities(head, features, state["mean"], state["std"], roller.temperature,roller.mixture)
    ctx = GC.prefix_cache(d,M.context_noise((p[:,past],g[:,past],v[:,past]),tau,generator),code[:,past],
                          data["prev_action"][:,past],(world.belief.memory(beliefs[:,past]),rin[:,past]),fx[:,past],None)
    gen = torch.Generator(device=device).manual_seed(seed+7)
    u, gate, q = torch.rand((3,n,draws),device=device,dtype=torch.float64,generator=gen)
    uniform = (49*u).long().clamp_max(48)
    proposed = torch.searchsorted(prob.double().cumsum(1),q.contiguous()).clamp_max(48)
    eye = torch.where(gate<.8,proposed,uniform)
    forced = np.array([closest(k.current_cell,np.isin(np.arange(49),k.qualified) if k.qualified else None) for k in cases])
    force = torch.as_tensor(forced,device=device)[:,None].expand(-1,draws)
    at = torch.arange(n,device=device)
    rr = at.repeat_interleave(draws)
    t = HISTORY
    is_mob = cases[0].cohort.startswith("original_")
    target_cells = torch.as_tensor([max(0,k.next_cell) for k in cases],device=device)
    true_y = torch.as_tensor([k.wanted for k in cases],device=device)
    actual = torch.as_tensor([k.next_cell >= 0 for k in cases],device=device)
    target_fix = C.CENTRES.to(device)[torch.as_tensor([closest(max(0,k.next_cell)) for k in cases],device=device)]
    target_slot = (M.window(target_fix) == target_cells[:,None]).long().argmax(-1)
    target_image = M.cell_pixels(M.crop(frame[:,t+1],target_fix))[at,target_slot].repeat_interleave(draws,0)
    future = target_fix[rr,None]
    future_cells = M.window(future[:,0])
    outcomes = []
    arm_windows = (uniform,eye,uniform,eye,force,force)
    for j, w in enumerate(arm_windows):
        fixr = C.CENTRES.to(device)[w.flatten()]
        pixels = M.crop(frame[rr,t],fixr)
        if j in (2,3,5):
            pixels = BLUR(pixels,world.perception.acuity)
        fine = world.perception.sharp(pixels)
        src = M.Percept(p[rr,t],fine,v[rr,t],fixr)
        tok = world.belief.tokens(world.belief.percept_embed(src,record[rr,t])[:,None],
                                  *(data[k][rr,t,None] for k in ("reward","terminated","action")))
        reply,_ = world.belief(tok,M.carry_rows(carry,rr))
        belief = reply[:,1:2]
        out = world.outcome.features(belief[:,0],None)
        r = data["reward"][rr,t+1]
        alive = ~data["terminated"][rr,t+1]
        lp = world.outcome.reward_logp(out,r)
        clogit = world.outcome.cont_logit(out,r).float()
        clogp = F.logsigmoid(torch.where(alive,clogit,-clogit))
        prior = GC.subset_cache(ctx,rr,lambda x:x)
        # Same source context-noise draws and same successor sampling draws in each branch.
        sg = torch.Generator(device=device).manual_seed(seed+31)
        prior = M.context_pass(d,(p[rr,t,None],fine[:,None],v[rr,t,None]),data["prev_action"][rr,t,None],
                               (memory[rr],rin[rr,t,None]),fixr[:,None],prior,cfg,sg)
        pn,gn,vn = M.sample(d,(p.shape[2:],g.shape[2:],v.shape[2:]),data["prev_action"][rr,t+1,None],
                            (world.belief.memory(belief),rin[rr,t+1,None]),future,prior,cfg,sg)
        col = torch.arange(len(rr),device=device)
        slot = target_slot[rr]
        if is_mob:
            scores = readers.read("mob",True,torch.cat((gn[col,0,slot],vn[:,0]),-1))
        else:
            scores = readers.read(cases[0].next_cell,False,torch.cat((pn[col,0,target_cells[rr]],vn[:,0]),-1))
        mu, sd = world.pixels(world.tsp.reconstruct(gn[:,0],vn[:,0],future_cells),vn[:,0],future_cells)
        vis = -M.pixel_nll(mu[col,slot],sd[col,slot],target_image).mean(-1)
        ans = torch.stack((scores.argmax(1)==true_y[rr], scores[col,true_y[rr]],vis,lp,clogp),-1)
        del prior
        ans[~actual[rr],:3] = float("nan")
        outcomes.append(ans.reshape(n,draws,-1))

    qualified = np.stack([np.isin(np.arange(49),k.qualified) if k.qualified else (WIN==k.current_cell).any(-1) for k in cases])
    coverage = (prob*.8+.2/49).cpu().numpy()
    if is_mob:
        f = C.CENTRES.to(device)[torch.as_tensor(forced,device=device)]
        raw = M.crop(frame[:,t],f)
        local = (M.window(f) == torch.as_tensor([k.current_cell for k in cases],device=device)[:,None]).long().argmax(1)
        coarse = readers.read("mob",False,torch.cat((p[at,t,torch.as_tensor([k.current_cell for k in cases],device=device)],v[:,t]),-1))
        sharp = readers.read("mob",True,torch.cat((world.perception.sharp(raw)[at,local],v[:,t]),-1))
        blur = readers.read("mob",True,torch.cat((world.perception.sharp(BLUR(raw,world.perception.acuity))[at,local],v[:,t]),-1))
        source_real = torch.stack((coarse.argmax(1),sharp.argmax(1),blur.argmax(1)),1).cpu().tolist()
        real = readers.read("mob",True,torch.cat((world.perception.sharp(M.crop(frame[:,t+1],target_fix))[at,target_slot],v[:,t+1]),-1))
        verified = (real.argmax(1)==true_y).cpu().tolist()
    else:
        features = torch.cat((p[:,-2:,cases[0].next_cell],v[:,-2:]),-1)
        pred = readers.read(cases[0].next_cell,False,features).argmax(-1)
        source_real = pred.cpu().tolist()
        verified = (pred[:,1]==true_y).cpu().tolist()
    draws_np = torch.stack(outcomes,1).cpu().numpy()
    return [dict(case=asdict(k), actual_reader=verified[i] if k.next_cell>=0 else None,
                 source_reads=source_real[i], forced_window=int(forced[i]),
                 covers=[float((coverage[i]*qualified[i]).sum()),float(qualified[i].mean())],
                 position_covers=[float(coverage[i, (WIN==k.current_cell).any(-1)].sum()),
                                  float((WIN==k.current_cell).any(-1).mean())],
                 scores=[[[float(x) if np.isfinite(x) else None for x in a] for a in arm] for arm in draws_np[i]])
            for i,k in enumerate(cases)]


def report(rows):
    rng = np.random.default_rng(381105)

    def delta(a,e):
        eps, inv = np.unique(e,return_inverse=True)
        n = np.bincount(inv,minlength=len(eps))
        x = np.bincount(inv,weights=a,minlength=len(eps))
        draw = rng.integers(len(n),size=(6000,len(n)))
        return [float(a.mean()),*np.quantile(x[draw].sum(1)/n[draw].sum(1),[.025,.975]).tolist()]

    result = {}
    for k in dict.fromkeys(x["case"]["cohort"] for x in rows):
        block = [x for x in rows if x["case"]["cohort"]==k]
        scores = np.asarray([x["scores"] for x in block], dtype=float).mean(2)
        e = np.asarray([x["case"]["episode"] for x in block])
        metrics = {}
        for j,m in enumerate(METRICS):
            available = np.isfinite(scores[:,:,j]).all(1)
            if available.any():
                a,b,c,d,hi,lo = scores[available,:,j].T
                metrics[m] = dict(n=int(available.sum()),arm_means=dict(zip(ARMS,scores[available,:,j].mean(0).tolist())),
                                  eye_vs_uniform=delta(b-a,e[available]),forced_fine=delta(hi-lo,e[available]),
                                  excess_fine_benefit=delta((b-d)-(a-c),e[available]))
        reads = [x for x in block if x["actual_reader"] is not None]
        result[k] = dict(n=len(e),episodes=len(set(e)),coverage=np.asarray([x["covers"] for x in block]).mean(0).tolist(),
                         position_coverage=np.asarray([x["position_covers"] for x in block]).mean(0).tolist(),
                         factual_successor_reader=np.mean([x["actual_reader"] for x in reads]).item() if reads else None,
                         metrics=metrics)
        if k.startswith("original"):
            result[k]["still_fine_only"] = sum(x["source_reads"][0]!=x["case"]["wanted"] and
                                                x["source_reads"][1]==x["case"]["wanted"] for x in block)
        else:
            result[k]["factual_source_reader"] = float(np.mean([x["source_reads"][0]==x["case"]["previous"] for x in block]))
    return result


def main():
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(labels)
    ck = E.load(OUT.parent / "train/eye_5000.pt")
    cfg, world = E.load_world(torch.device("cuda"))
    assert ck["fingerprint"] == E.fingerprint(world)
    head = E.ARM.LookHead(2*world.denoiser.W).cuda().eval()
    state = ck["eye"]
    head.load_state_dict(state["candidate"])
    state.update(mean=state["mean"].cuda(),std=state["std"].cuda())
    cases = previous_cases(labels) + inventory_cases(labels)
    print("historical",[(q.cohort,q.source,q.current_cell,q.next_cell) for q in cases if q.cohort.startswith("original")],flush=True)
    print("calibrating TRAIN-only readers",flush=True)
    readers = Readers(world,cfg)
    result_path = OUT/"targeted_eye_rows.json"
    data = json.loads(result_path.read_text()) if result_path.exists() else []
    for name in dict.fromkeys(x.cohort for x in cases):
        rest = [x for x in cases if x.cohort==name]
        already = [x["case"] for x in data if x["case"]["cohort"] == name]
        if already:
            expected = json.loads(json.dumps([asdict(x) for x in rest]))
            if already != expected:
                raise RuntimeError(f"The source panel changed for {name}")
            continue
        draws = 12 if name.startswith("original") else 4
        for i in range(0,len(rest),4):
            with T.autocast(torch.device("cuda"),cfg):
                data.extend(evaluate(world,cfg,head,state,eps,rest[i:i+4],readers,draws,13941+i*13))
        print(name, json.dumps(report([x for x in data if x["case"]["cohort"]==name])),flush=True)
        result_path.write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")
        (OUT/"targeted_eye.json").write_text(json.dumps(report(data), indent=1, allow_nan=False)+"\n")


if __name__=="__main__":
    main()

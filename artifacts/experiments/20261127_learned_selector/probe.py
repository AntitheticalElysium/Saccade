"""Independent proposal network trained on sensor-aligned memory coverage.

The teacher uses only the trained location and camera codes. Terrain IDs and
simulator positions are never inputs to the ranker. Recorded displacement is
the existing motion sensor. Keep the denoiser's learned read/null gate frozen.
"""
from collections import defaultdict
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
SD = importlib.import_module("artifacts.experiments.20261126_frame_read.score_diag")
LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
FR, PL, DEV = W.FR, W.PL, W.DEV
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
OUT.mkdir(exist_ok=True)
SPLIT = HERE.parent / "20261126_score_split" / "run"


class Selector(nn.Module):
    def __init__(self, blind=False):
        super().__init__()
        self.blind = blind
        self.net = nn.Sequential(nn.Linear(FR.NF, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, facts, belief=None):
        x = facts.float()
        if self.blind:
            # Omit direct entering/overlap counts, including glimpse variants.
            x = x.clone()
            x[..., :5] = 0
        return self.net(x)[..., 0]


def examples(parts, episodes, max_frames=720):
    for ix in range(0, len(episodes), 8):
        group = []
        for row in episodes[ix:ix+8]:
            n = min(len(row["p"]), max_frames)
            group.append({k: torch.as_tensor(row[k])[:n] for k in ("p", "v", "g", "fix", "prev_action", "pos")})
        saved = []

        def hook(mem, tt, x, active):
            t = mem.frame
            if t < 9 or t % 3:
                return
            b = torch.nonzero(active, as_tuple=True)[0]
            if not len(b):
                return
            cover, ok = SD.cover_of(mem, b, tt[b], x[b], t)
            kind, age = SD.kinds_of(cover, tt[b])
            needed = kind == 1
            use = needed.any(-1)
            if not bool(use.any()):
                return
            f, _ = mem.facts(b, tt[b], x[b], t)
            for i in torch.nonzero(use, as_tuple=True)[0].tolist():
                valid = ok[i]
                saved.append((f[i,valid].detach().cpu().half(),
                              cover[i,valid][:,needed[i]].cpu(), age[i,needed[i]].cpu()))

        FR.run_lanes(parts, group, hook=hook)
        yield from saved
        print("encoded episodes", ix + len(group), flush=True)


def sampled_training(samples):
    """Keep four strong donors and an age-stratified sample of alternatives."""
    gen = torch.Generator().manual_seed(4401)
    xx, yy, selected = [], [], []
    for f, cov, _ in samples:
        gain = cov.sum(-1).float()
        pos = gain.topk(min(4, len(gain))).indices
        strata = torch.arange(len(f)).tensor_split(4)
        rest = torch.cat([b[torch.randperm(len(b), generator=gen)[:16]] for b in strata])
        ix = torch.cat((pos, rest)).unique()
        xx.append(f[ix])
        yy.append(gain[ix])
        selected.append(len(ix))
    return torch.cat(xx).to(DEV), torch.cat(yy).to(DEV), selected


@torch.no_grad()
def measure(samples, selectors):
    totals = defaultdict(lambda: np.zeros((3,2),dtype=np.int64))
    for f,cov,age in samples:
        f = f.to(DEV)
        pri = f[...,0].float()
        for name, score in [("prior", pri), ("recency", torch.arange(len(f),device=DEV)),
                            *((label, model(f)) for label, model in selectors.items())]:
            # Only use recency to break exact score ties.
            ix = score.flip(0).argsort(descending=True, stable=True)[:4]
            hit = cov[len(f)-1-ix.cpu()].any(0)
            for j, (lo, hi) in enumerate(((2,16),(17,64),(65,10**6))):
                b = (age>=lo) & (age<=hi)
                totals[name][j] += int((hit & b).sum()), int(b.sum())
    return {k: {"counts":v.tolist(), "coverage":(v[:,0]/v[:,1]).tolist(),
                "overall":float(v[:,0].sum()/v[:,1].sum())} for k,v in totals.items()}


def sample_learning():
    torch.manual_seed(33)
    parts = PL.load()
    train = LOC.train_data()
    panel = torch.load(LOC.LM.DATA / "tokens_panel.pt", map_location="cpu", weights_only=False)
    n_train=int(os.environ.get("SELECTOR_TRAIN_EPISODES","96"))
    n_test=int(os.environ.get("SELECTOR_TEST_EPISODES","96"))
    train_rows = list(examples(parts, train[:n_train]))
    test_rows = list(examples(parts, panel[:n_test]))
    x, gains, _ = sampled_training(train_rows)
    print("queries train and DEV",len(train_rows),len(test_rows),"candidate training count",len(x),flush=True)
    base = (gains>0)
    models = {}
    for name, blind in (("learned", False), ("without_overlap_facts", True)):
        rank = Selector(blind).to(DEV)
        opt = torch.optim.AdamW(rank.parameters(),lr=0.002)
        # Counts come from held pose-aligned observations, before asking the denoiser
        # how to weight a frame. Train on both zero and nonzero examples.
        for epoch in range(16):
            epoch_loss = 0.0
            for ix in torch.randperm(len(x),device=DEV).split(2048):
                target = gains[ix].log1p()
                loss = ((rank(x[ix])-target).square() * torch.where(base[ix],2.,1.)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += float(loss.detach())*len(ix)
            if epoch in (0,7,15):
                print(name,epoch,epoch_loss/len(x),flush=True)
        models[name] = rank.eval().requires_grad_(False)
        torch.save(rank.state_dict(),OUT/(name+".pt"))
    res = measure(test_rows, models)
    (OUT/"coverage.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2),flush=True)


def reading():
    previous_fetch = FR.FrameMemory.fetch
    world_load = W.load_world
    source = inspect.getsource(W.LM.panel)
    n = int(os.environ.get("SELECTOR_DRAW_EPISODES","24"))
    q = int(os.environ.get("SELECTOR_DRAW_STARTS","16"))
    scope = vars(W.LM).copy()
    scope.update(AUDIT_EPISODES=n,AUDIT_STARTS=q)
    exec(source.replace("[:8 if smoke else 120]","[:AUDIT_EPISODES]").replace("6 if smoke else 40","AUDIT_STARTS"),scope)
    W.LM.panel=scope["panel"]

    arms = os.environ.get("SELECTOR_READ_ARMS","shared,learned").split(",")
    rank = None
    if "learned" in arms:
        rank = Selector().to(DEV)
        rank.load_state_dict(torch.load(OUT/"learned.pt",map_location=DEV,weights_only=True))
        rank.eval().requires_grad_(False)
    if arms == ["predictive"]:
        arms.append("predictive_slot")
    utility_rank = None
    if any(name in arms for name in ("predictive","predictive_slot")):
        saved=torch.load(OUT/"utility_selector.pt",map_location=DEV,weights_only=True)
        utility_rank=FR.FrameScore(saved["belief_dim"]).to(DEV)
        utility_rank.load_state_dict(saved["weights"])
        utility_rank.eval().requires_grad_(False)
    code_rank=None
    if "learned_codes" in arms:
        import code_selector
        saved=torch.load(OUT/"code_selector.pt",map_location=DEV,weights_only=True)
        code_rank=code_selector.CodeSelector(saved["motion_dims"]).to(DEV)
        code_rank.load_state_dict(saved["weights"])
        code_rank.eval().requires_grad_(False)

    def fetch_codes(mem, read_score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        select = lambda f, _: code_rank(code_selector.features(mem,b,t,xq,f))
        return previous_fetch(mem,select,b,t,xq,belief,k,explore,gen,unc_now)

    def fetch_ranking(select):
        def fetch(mem, read_score, *args, **kwargs):
            return previous_fetch(mem,select,*args,**kwargs)
        return fetch

    def fetch_slot(mem, read_score, b,t,xq,belief,k,explore=0,gen=None,unc_now=None):
        def select(facts, bel):
            utility=utility_rank(facts,bel)
            if k < 2 or utility.shape[-1] < 2:
                return utility
            valid=facts[...,6]>0
            old=read_score(facts,bel).masked_fill(~valid,-float("inf"))
            m=min(3, facts.shape[-2])
            keep=facts.shape[-2]-1-old.flip(-1).argsort(descending=True,stable=True)[...,:m]
            protected=torch.arange(m,0,-1,device=utility.device,dtype=utility.dtype)+2
            # Use a monotone bounded mapping so protection does not change
            # the learned order of the remaining candidates.
            return utility.tanh().scatter(-1,keep,protected.expand_as(keep))
        return previous_fetch(mem,select,b,t,xq,belief,k,explore,gen,unc_now)

    implementations={"shared":previous_fetch, "learned":fetch_ranking(rank), "predictive":previous_fetch,
                     "predictive_slot":fetch_slot,
                     "prior_rank":fetch_ranking(lambda f, _:f[...,0].float()), "learned_codes":fetch_codes}
    for title in arms:
        FR.FrameMemory.fetch = implementations[title]
        W.RUN=SPLIT
        W.load_world=world_load

        def load(update):
            model, cfg, parts = world_load(update)
            if title == "predictive":
                parts["selector"] = utility_rank
            W.RUN=OUT/title
            W.RUN.mkdir(exist_ok=True)
            return model,cfg,parts

        W.load_world=load
        W.reading1(2000)


if __name__ == "__main__":
    {"fit":sample_learning,"read":reading}[sys.argv[1]]()

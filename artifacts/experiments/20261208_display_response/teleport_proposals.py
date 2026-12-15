"""Inspect every coarse proposal without changing the viewer's selection or its presentation."""
from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D
from .teleport_attribution import T, OUT, NAMES, peak, summary

TRACK = T.TRACK
PLAY = T.PLAY
VIEW = T.VIEW


class Sink:
    def draw(self, state):
        return state


def points(row, rendered=False):
    return [(float(q[0])+32*rendered,float(q[1])) if q is not None else (np.nan,np.nan)
            for q in (row["pac"],*row["ghosts"])]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader = PLAY.load_reader(T.READER)
    world_model,cfg = PLAY.OVERLAY.PLAY.load(T.CKPT,torch.device("cuda"),reader.world_sha256)
    eps = D.load_split(cfg)["dev"]
    eye = (*VIEW.qualified_eye(T.CKPT)[:-1],1.)
    readouts = json.loads((OUT/"teleport_attribution.json").read_text())
    varied = Counter(row["tape"] for row in readouts["events"]
                     if row["actor"] == "red" and row["to_player"] and row["tape"] != 0)
    options = [0]
    if varied:
        options.append(varied.most_common(1)[0][0])
    else:
        options.append(1)
    combined = {name:Counter() for name in NAMES}
    summaries,all_events=[],[]
    phase_path, hidden_path = T.SUP/"phase-reader.pt", T.SUP/"hidden-reader.pt"
    supplement = PLAY.Supplement(reader,hidden_path)
    base = VIEW.display_class("latent",phase_path,True,False,OUT/"response.pt")

    class Display(base):
        def draw_state(self,state,reward):
            self.last_input = state
            return super().draw_state(state,reward)

    for k in options:
        data = np.load(T.OUT/f"tape{k}.npz")
        t, i, seed = (int(data[f]) for f in ("prefix","index","seed"))
        args = SimpleNamespace(episode=i,prefix=t,seed=seed,published_eye=True,
                               hidden_reader=hidden_path,phase_reader=phase_path,response_reader=OUT/"response.pt")
        world = VIEW.make_world("constrained",world_model,cfg,eps,args,reader,eye)
        assert len(world.response_prefix)>0 and world.proposals.count==8
        fields = D.episode_fields(eps[i])
        level = int(fields["level"][t-1])
        display = Display(reader,Sink(),level,supplement=supplement,tracks=PLAY.ActorTracks())
        display.reset(world)
        keys = data["keys"]
        recent = sorted([x["to_frame"] for x in readouts["events"] if x["tape"]==k and x["to_player"]])
        stop = min(len(keys), max(260,recent[-1]+8) if recent else 260)
        empty = np.full((5,8,2,2),np.nan,np.float32)
        xyz = [points(display.frame,rendered=True)]
        phase = [int(display.frame["phase"])]
        scared = [bool(display.last_input["frightened"])]
        evidence = [TRACK.actor_choices(reader,world.initial_tokens.cpu().reshape(1,81,16))[0]]
        pool_quality = [(empty,0)]
        status = [display.response.presentation.guard.status]
        paired_drift = []
        captured = []

        def inspect(p,h,j):
            raw = TRACK.actor_choices(reader,p.float().cpu(),supplement,h.float().cpu())
            pos = np.full_like(empty,np.nan)
            for lane,row in enumerate(raw):
                for a,heads in enumerate(row):
                    for probe,source in enumerate(heads):
                        v = peak(source)
                        if v is not None:
                            pos[a,lane,probe]=v
            captured.append((raw[j],pos,int(j)))

        world.proposals.observe_pool = inspect
        for step,key in enumerate(keys[:stop]):
            obs,fix,_ = world.advance(int(key))
            display.advance(obs,fix)
            assert world.learned_look and len(captured)==1
            ev,pool,pick=captured.pop()
            evidence.append(ev)
            pool_quality.append((pool,pick))
            xyz.append(points(display.frame,rendered=True))
            phase.append(int(display.frame["phase"]))
            scared.append(bool(display.last_input["frightened"]))
            status.append(display.response.presentation.guard.status)
            paired_drift.append(float((obs.periphery.cpu()-torch.from_numpy(data["p"][step])).abs().max()))
            if obs.terminal:
                break
        xyz, phase, scared = np.asarray(xyz),np.asarray(phase),np.asarray(scared)
        report,events = summary(xyz,phase,scared,evidence,pool_quality,case=k)
        for name in NAMES:
            combined[name].update(report[name])
        for event in events:
            if event["actor"] == "pacman":
                a,b=event["from_frame"],event["to_frame"]
                event["identity_guard_during_gap"]=status[a+1:b]
        all_events.extend(events)
        withheld=int(sum(s=="withheld" and not np.isfinite(pos[0][0]) and z==0
                         for s,pos,z in zip(status,xyz,phase)))
        fig=dict(tape=k, observations=len(phase), sampled=len(phase)-1,
                 actor_counts=report, player_absences_explicitly_identity_withheld=withheld,
                 matches_existing_latents_within_1e_5=int((np.asarray(paired_drift)<1e-5).sum()),
                 periphery_abs_max_diff=float(max(paired_drift)))
        summaries.append(fig)
        print(json.dumps(fig),flush=True)
        report=dict(actors=combined,tapes=summaries,events=all_events)
        (OUT/"teleport_live_proposals.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

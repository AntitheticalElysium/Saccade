"""Independent reader votes at the old display's visible discontinuities."""
import json
from collections import Counter
import numpy as np
import torch

from .tapes import PLAY, TRACK, SUP, READER, OUT


def strongest(source):
    i=source.probability.argmax()
    p=source.probability[i]
    if p>.15 and p>1-source.probability.sum():
        return source.xy[i]
    return None


def main():
    torch.set_num_threads(2)
    reader=PLAY.load_reader(READER)
    supplement=PLAY.Supplement(reader,SUP/"hidden-reader.pt")
    report={}
    for k in range(10):
        base=np.load(OUT/f"screen-{k}.npz")
        obs=np.load(OUT/f"tape{k}.npz")
        old,phase=base["baseline"],base["phase"]
        both=(phase[1:]==0)&(phase[:-1]==0)
        ii,jj=np.where((TRACK.distance(old[:-1],old[1:])>16)&both[:,None])
        all_rows=TRACK.actor_choices(reader,torch.from_numpy(obs["p"]),supplement,torch.from_numpy(obs["h"]))
        counts=[Counter(),Counter()]
        for step,actor in zip(ii,jj,strict=True):
            all_sources=all_rows[step]
            out=counts[int(actor>0)]
            out["jumps"]+=1
            here=old[step+1,actor]
            previous=old[step,actor]
            sources=all_sources[actor]
            votes=[strongest(s) for s in sources]
            matches=[p is not None and TRACK.distance(p,here)<=8 for p in votes]
            near=any(s.select(previous,14,.06)[0] is not None for s in sources)
            out["nearby_alternative"]+=int(near)
            out["both_support_destination"]+=int(all(matches))
            out["distant_only"]+=int(all(matches) and not near)
            out["neither_supports_destination"]+=int(not any(matches))
            bypass=base["rawphase"][step]!=0 or base["rawphase"][step+1]!=0
            exposed=actor>0 and (base["scared"][step] or base["scared"][step+1])
            out["phase_or_fright"]+=int(bypass or exposed)
        current=base["supported"]
        active=base["supported_phase"]==0
        for actor in range(5):
            out=counts[int(actor>0)]
            valid=active if actor==0 else active & ~base["supported_scared"]
            for t in np.flatnonzero(valid & ~np.isfinite(current[:,actor,0])):
                if t==0:
                    continue
                out["missing"]+=1
                peaks=[strongest(s) for s in all_rows[t-1][actor]]
                if all(p is None for p in peaks):
                    out["neither_confident"]+=1
                elif all(p is not None for p in peaks) and TRACK.distance(*peaks)<=8:
                    out["agreement_while_missing"]+=1
                    prior=np.flatnonzero(np.isfinite(current[:t,actor,0]))
                    if len(prior) and min(TRACK.distance(current[prior[-1],actor],p) for p in peaks)>16:
                        out["agreed_but_distant"]+=1
                else:
                    out["mixed_while_missing"]+=1
        report[k]=counts
    (OUT/"evidence.json").write_text(json.dumps(report,indent=2)+"\n")
    for group in (range(6),range(6,10)):
        print([sum((report[i][j] for i in group if i in report),Counter()) for j in (0,1)])


if __name__=="__main__":
    main()

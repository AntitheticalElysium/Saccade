"""Attribute active-play actor disappearances and far returns on identical demo tapes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .online import MODE
from .samples import T, OUT

NAMES = ("pacman", "red", "pink", "cyan", "orange")
DISTANCE = T.TRACK.distance


def peak(source):
    i = int(np.argmax(source.probability))
    p = float(source.probability[i])
    return source.xy[i] if p > max(.15, 1-float(source.probability.sum())) else None


def matches(peaks, xy, radius=10):
    return int(sum(x is not None and DISTANCE(xy,x) <= radius for x in peaks))


def summary(xy, phase, scared, evidence, pool=None, case=0):
    """Compare appearance evidence against the actual displayed position, within active play."""
    present = np.isfinite(xy[:,:,0])
    result = {name: Counter() for name in NAMES}
    events = []
    for a,name in enumerate(NAMES):
        stats = result[name]
        last = None
        for t in range(len(xy)):
            if phase[t] != 0 or (a and scared[t]):
                last = None
                continue
            stats["active"] += 1
            raw = evidence[t][a]
            votes = [peak(s) for s in raw]
            if not present[t,a]:
                stats["absent"] += 1
                if last is None:
                    stats["absent_no_prior_active_track"] += 1
                    continue
                old = xy[last,a]
                near = matches(votes,old,14)
                if near:
                    group = "nearby_confident_peak"
                elif all(x is None for x in votes):
                    group = "no_confident_peak"
                elif len(votes)==2 and all(x is not None for x in votes) and DISTANCE(*votes)<=8:
                    group = "two_peaks_agree_elsewhere"
                else:
                    group = "split_or_one_peak_elsewhere"
                stats["absent_"+group] += 1
                if t-last==1:
                    stats["gap_starts_"+group] += 1
                if len(raw)==2 and all(s.probability.sum()<.1 for s in raw):
                    stats["absent_both_heads_under_10pct"] += 1
                if pool is not None:
                    candidates, picked = pool[t]
                    slots = candidates[a]
                    supported = np.all(np.isfinite(slots),axis=(1,2))
                    available = np.all(DISTANCE(slots,old)<14,axis=1) & supported
                    if available[picked]:
                        stats["absent_selected_candidate_nearby"] += 1
                    elif available.any():
                        stats["absent_only_other_candidate_nearby"] += 1
                    else:
                        stats["absent_no_candidate_nearby"] += 1
                continue
            if last is None:
                last=t
                continue
            old, current = xy[last,a], xy[t,a]
            d = float(DISTANCE(old,current))
            gap = t-last-1
            start = last
            last = t
            if d <= 16:
                continue
            kind = "return" if gap else "consecutive_jump"
            stats[kind] += 1
            if gap:
                stats["long_return" if gap>6 else "short_return"] += 1
            directed = False
            if a and present[t,0] and present[t-1,0]:
                pac=xy[t,0]
                directed=bool(DISTANCE(xy[t-1,0],pac)<=12 and DISTANCE(old,pac)>18 and DISTANCE(current,pac)<=10)
            support = matches(votes,current)
            nearby = any(s.select(old,14,.035)[0] is not None for s in raw)
            stats[f"{kind}_support_{support}"] += 1
            stats[f"{kind}_nearby_alternative"] += int(nearby)
            if directed:
                stats[f"{kind}_to_player"] += 1
                stats[f"{kind}_to_player_support_{support}"] += 1
                stats[f"{kind}_to_player_nearby"] += int(nearby)
            if not a:
                for g in range(1,5):
                    if present[t,g] and DISTANCE(current,xy[t,g])<=10 and DISTANCE(old,xy[t,g])>18:
                        stats[f"{kind}_next_to_{NAMES[g]}"] += 1
            events.append(dict(tape=case,actor=name,kind=kind,from_frame=start,to_frame=t,hidden_frames=gap,
                               from_xy=old.tolist(), to_xy=current.tolist(), distance=d,
                               to_player=directed,destination_votes=support,nearby_alternative=nearby,
                               active_player_xy=xy[t,0].tolist() if present[t,0] else None))
    return result,events


def contact_checks(xy, phase, frightened, evidence):
    shown = np.isfinite(xy[...,0])
    counts = {name: Counter() for name in NAMES[1:]}
    stable_player = np.r_[False, shown[1:,0] & shown[:-1,0] & (DISTANCE(xy[1:,0],xy[:-1,0]) <= 12)]
    for a,name in enumerate(NAMES[1:],1):
        out = counts[name]
        # Count plausible reader failure signals even when continuity prevents a displayed jump.
        for t in np.flatnonzero(stable_player & (phase==0) & ~frightened):
            old = xy[t-1,a]
            if (phase[t-1]!=0 or frightened[t-1] or not shown[t-1,a]
                    or DISTANCE(old,xy[t,0])<=18):
                continue
            votes = [peak(q) for q in evidence[t][a]]
            if any(q is not None and DISTANCE(q,xy[t,0])<=10 and DISTANCE(q,old)>16 for q in votes):
                out["reader_jump_to_player"] += 1
                if not shown[t,a]:
                    out["reader_jump_withheld"] += 1
                elif DISTANCE(old,xy[t,a])>16:
                    out["reader_jump_displayed"] += 1
                else:
                    out["reader_jump_kept_continuous"] += 1
        # Cross-phase returns may include legitimate lifecycle resets. Keep those out of the active-jump count.
        active = np.flatnonzero(shown[:,a] & (phase==0))
        for t,u in zip(active[:-1],active[1:],strict=True):
            if (not stable_player[u] or DISTANCE(xy[t,a],xy[u,a])<=16 or DISTANCE(xy[t,a],xy[u,0])<=18):
                continue
            near = DISTANCE(xy[u,a],xy[u,0])
            kind = "phase_or_fright" if ((phase[t:u+1]!=0).any() or frightened[t:u+1].any()) else "active"
            for radius in (10,14):
                if near<=radius:
                    out[f"returns_within_{radius}_{kind}"] += 1
    return counts


def saved(out):
    all_counts={name:Counter() for name in NAMES}
    contacts={name:Counter() for name in NAMES[1:]}
    rows=[]
    tapes=[]
    for k in range(10):
        saved_data=torch.load(OUT/f"dream{k}.pt",weights_only=False,map_location="cpu",mmap=True)
        with np.load(OUT/f"tracks_{MODE}_{k}.npz") as track:
            xy,phase,scared=(track[n] for n in ("xy","phase","fright"))
        assert len(xy)==len(saved_data["evidence"])
        report,events=summary(xy,phase,scared,saved_data["evidence"],case=k)
        rows.extend(events)
        for name in NAMES:
            all_counts[name].update(report[name])
        for name, group in contact_checks(xy,phase,scared,saved_data["evidence"]).items():
            contacts[name].update(group)
        tapes.append(dict(tape=k,observations=len(phase),actors=report))
    result=dict(mode=MODE,observations=sum(d["observations"] for d in tapes),actors=all_counts,
                contacts=contacts,tapes=tapes,events=rows)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"observations":result["observations"],"actors":all_counts},indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    saved(args.out)

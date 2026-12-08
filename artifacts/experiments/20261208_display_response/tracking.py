"""Associate visible detections jointly when the individual winners disagree with the displayed tracks."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .samples import T


def restore(raw,tracked,display,options):
    if raw["phase"] or raw["frightened"]:
        return tracked
    ghosts=list(tracked["ghosts"])
    for i,(point,track) in enumerate(zip(raw["ghosts"],display.actors[1:],strict=True)):
        if track.last is None:
            continue
        if point is not None and T.TRACK.distance(track.last,point)<=14:
            ghosts[i]=point
        elif ghosts[i] is None:
            local=[source.select(track.last,13,.004) for source in options()[i+1]]
            position=max(local,key=lambda choice:choice[1])[0]
            if position is not None:
                ghosts[i]=position
    return {**tracked,"ghosts":ghosts}


def associate(raw,tracked,display,options):
    if raw["phase"] or raw["frightened"]:
        return tracked
    visible=[(j,p) for j,p in enumerate(raw["ghosts"]) if p is not None]
    if not visible:
        return tracked
    tracks=display.actors[1:]
    # Give each track a private missing-detection assignment.
    cost=np.full((4,len(visible)+4),1.e4)
    for i,track in enumerate(tracks):
        cost[i,len(visible)+i]=20.
        for col,(identity,pos) in enumerate(visible):
            if track.last is None:
                if i==identity:
                    cost[i,col]=0.
                continue
            step=T.TRACK.distance(track.last,pos)
            if step<=14:
                cost[i,col]=step+(0 if i==identity else 7.)
    output=list(tracked["ghosts"])
    row,col=linear_sum_assignment(cost)
    used=set()
    for i,j in zip(row,col,strict=True):
        if j<len(visible):
            owner,pos=visible[j]
            output[i]=pos
            used.add(owner)
    for i,j in zip(row,col,strict=True):
        if j>=len(visible) and i in used:
            output[i]=None
    return {**tracked,"ghosts":output}

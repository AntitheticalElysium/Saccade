"""Causal decisions shared by the replay audit and the live presentation."""
from .samples import T


def near(row):
    return (row["pac"] is not None and not row["frightened"] and
            any(p is not None and T.TRACK.distance(p,row["pac"])<=13 for p in row["ghosts"]))


def local_motion(raw,tracked,display,evidence):
    point=raw["pac"]
    prev=display.actors[0].last
    if point is not None and (prev is None or T.TRACK.distance(point,prev)<=30):
        return {**tracked,"pac":point,"heading":raw["heading"]}
    return tracked


def player_update(raw,tracked,display,evidence):
    point=raw["pac"]
    track=display.actors[0]
    if point is None:
        return tracked
    if (track.last is None or T.TRACK.distance(track.last,point)<=30 or
        (track.hidden and all(source.select(point,10,.15)[0] is not None for source in evidence()[0]))):
        return {**tracked,"pac":point,"heading":raw["heading"]}
    return tracked


def phase_decision(gru,event,previous,delay=False,strict=False):
    phase=int(gru.argmax())
    if event is None or previous not in (0,2) or phase not in (0,2):
        return phase,False
    cut=.8 if strict else .6
    if previous==2:
        return (2 if phase==2 or event>.35 else 0),False
    if event>=cut:
        return 2,not delay
    return (2 if phase==2 and event>=.25 else 0),False

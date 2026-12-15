"""Count clock histories and sample real ghost transitions in the two data stores."""
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np

from saccade import data as D

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
AUDIT = importlib.import_module('artifacts.experiments.20261206_pacman_production.audit')
J = importlib.import_module('artifacts.experiments.20261204_ap1p_world_test.judge')
SPLITS = {'v2': ('artifacts/pacman_v2', .05), 'v4': ('artifacts/pacman_support_v4', 0)}
GHOSTS = ('blinky', 'pinky', 'inky', 'clyde')


def clocks(phase):
    state = np.asarray(phase)
    hit = np.flatnonzero((state[:-1] == 2) & (state[1:] == 1)) + 1
    start = np.flatnonzero((state[:-1] == 0) & (state[1:] == 2)) + 1
    end = np.flatnonzero((state[:-1] != 4) & (state[1:] == 4)) + 1
    events = {'ready': hit.tolist(), 'terminal': end.tolist(), 'dying': np.flatnonzero(state[1:] == 2).tolist()}
    duration = []
    for t in hit:
        earlier = start[start < t]
        if len(earlier) and (state[earlier[-1]:t] == 2).all():
            events.setdefault('ready_with_visible_clock_start', []).append(int(t))
            duration.append(int(t - earlier[-1]))
    events['dying'] = [i + 1 for i in events['dying']]
    return events, duration


def presence(frame):
    maze = frame[24:272, J.PAD:J.PAD+224]
    return [bool(J.blobs(J.near(maze,J.COLOURS[k],J.TOL[k]),J.MIN_AREA[k],J.PAD,24)) for k in GHOSTS]


def ghost_sample(episodes, phase, seed):
    rng = np.random.default_rng(seed)
    population = []
    for i, state in enumerate(phase):
        # The whole chronological window is active, with no reset or clip boundary inside it.
        if len(state) < 9: continue
        windows = np.flatnonzero(np.convolve(np.asarray(state)==0, np.ones(9,dtype=int),mode='valid')==9)
        if len(windows):population.extend((i,int(s)) for s in windows[::9])
    selected = [population[j] for j in rng.choice(len(population),192,replace=False)]
    obs = np.array([[presence(f) for f in D.frames_of(episodes[i],t,t+8)] for i,t in selected])
    change = (obs[:,1:] != obs[:,:-1]).sum(-1).mean(1)
    claims = {'windows':len(selected),'owner_episodes':len({i for i,_ in selected}),
              'named_ghosts_per_frame': float(obs.sum(-1).mean()),
              'appearance_transitions_per_frame': float(change.mean()),
              'existing_ghost_stays_visible_next': float((obs[:,:-1]&obs[:,1:]).sum()/obs[:,:-1].sum())}
    index = rng.integers(len(change),size=(3000,len(change)))
    claims['appearance_transitions_interval'] = np.quantile(change[index].mean(1),(.025,.975)).tolist()
    return claims


def main():
    report = {}
    for j,(name,(corpus,monitor)) in enumerate(SPLITS.items()):
        episodes = D.load_split({'data':{'corpus':corpus,'monitor_fraction':monitor}})['train']
        durations, by_stratum = [], Counter()
        rows, phases = [], []
        for ep in episodes:
            e = D.episode_fields(ep)
            if 'game_state' not in e: raise KeyError(ep.key)
            phase = e['game_state'].numpy().copy()
            events, times = clocks(phase)
            strata = e.get('stratum','complete')
            phases.append(phase)
            by_stratum[strata] += len(events['ready'])
            durations.extend(times)
            rows.append(dict(key=ep.key,score=phase,events=events,stratum=strata))
        exposure = AUDIT.stream_exposures(rows,12_800_000,1)
        data = {'physical_clocks':len(durations),'physical_ready':int(sum(by_stratum.values())),
                'clock_length_histogram':dict(sorted(Counter(durations).items())),
                'physical_ready_by_stratum':dict(by_stratum),'emitted_clocks':exposure['events'],
                'emitted_observations':exposure['observations']}
        data['raw_ghost_visibility'] = ghost_sample(episodes,phases,29139+j)
        report[name] = data
        (HERE/'run/coverage.json').write_text(json.dumps(report,indent=2)+'\n')
        print(name,json.dumps(data),flush=True)


if __name__ == '__main__':
    main()

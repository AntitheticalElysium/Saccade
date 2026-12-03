"""Why the experiment routes about twice as many cells as the canonical code (training reading, 12-03): on the first
microbatches of the training stream, the experiment's compiled route against the canonical one, and for every row
only the experiment has, the canonical best earlier score, the best score among the last 8 frames' sightings, and
whether the best earlier pose is itself one of those recent sightings. Writes run/route_ties.json."""
import json
from types import SimpleNamespace

from . import parity as Q
import numpy as np
import torch

M, D, T3, X, DEV, P = Q.M, Q.D, Q.T3, Q.X, Q.DEV, Q.P


def main(updates=2):
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    weights = torch.load(Q.WEIGHTS, map_location='cpu', weights_only=False)['model']
    model_c, cfg_c = Q.canonical(saved, weights)
    place, loc = model_c.denoiser.place, model_c.denoiser.place.location
    eps = D.load_split(cfg)['train']
    spos, start = T3.PR.label_positions(eps)
    stream = T3.PR.PosStreams(eps, Q.STREAMS, P, seed=saved['world_seed'], targets_offsets=D.frame_offsets(eps))
    stream.load_state(saved['streams'])
    mem_e = SimpleNamespace(code=T3.PL.load()['code'].W.detach(), window=place.window)   # what the compiler reads
    provider = X.SupportedShards(shard=updates)
    rows_all = np.array_split(np.arange(Q.STREAMS), 2)
    provider.prepare(mem_e, stream, 64, updates, rows_all, spos, start)
    state = place.empty(Q.STREAMS, P, DEV)
    cells = loc.world.nonzero()[:, 0]
    out = []
    for u in range(1, updates + 1):
        provider.before_update(u)
        chunk = stream.next(64)
        pos = Q.positions(chunk, eps, cfg_c['memory']['sensor'])
        for rows in rows_all:
            packet = provider.lookup(chunk, rows)
            g = lambda k: torch.as_tensor(chunk[k][rows], device=DEV)
            run = place.run({k: v[rows] for k, v in state.items()}, torch.as_tensor(pos[rows], device=DEV), g('ts'),
                            g('fixation'), g('episode'), g('valid'), P)
            mine = set(zip(*(z.tolist() for z in (run.aligned.lane, run.aligned.time, run.aligned.dst))))
            theirs = list(zip(packet.coords[0].tolist(), packet.coords[1].tolist(), packet.coords[4].tolist(),
                              packet.phases[packet.group].tolist()))
            extra = [r for r in theirs if r[:3] not in mine]
            tie = recent_donor = 0
            empty = []
            gaps = []
            for lane, t, dst, phase in extra:                          # recompute both maxima for that cell
                seen = run.seen[lane][run.seen[lane, :, 0] >= 0]
                qu, qt, qp = int(chunk['episode'][rows][lane, t]), int(chunk['ts'][rows][lane, t]), pos[rows][lane, t]
                e = seen[seen[:, 0] == qu]
                poses, inv = torch.unique(e[:, 2:], dim=0, return_inverse=True)
                first = torch.full((len(poses),), 1 << 60, device=DEV).scatter_reduce(0, inv, e[:, 1], 'amin')
                d = int((cells == dst).nonzero()[0, 0])
                a = loc.sightings(loc.phase(torch.as_tensor(qp, device=DEV)[None]))[0, d]
                s = (loc.sightings(loc.phase(poses)) @ a / loc.W.shape[0]).amax(-1)
                old = first <= qt - place.window - 1
                near = torch.zeros(len(poses), dtype=torch.bool, device=DEV)
                near[inv[(e[:, 1] < qt) & (e[:, 1] >= qt - place.recent)]] = True
                if not old.any():
                    empty.append({'lane': lane, 't': t, 'ts': qt, 'sightings': len(e), 'first_ts': int(e[:, 1].min()),
                                  'valid_from': int(chunk['valid'][rows][lane].argmax()), 'ts_row': chunk['ts'][rows][lane].tolist()[:12]})
                    continue
                best, rival = s[old].max(), s[near].max() if near.any() else torch.tensor(-1.0)
                tie += bool(best == rival)
                recent_donor += bool((s[old & near] == best).any()) if (old & near).any() else 0
                gaps.append(float(best - rival))
            out.append({'update': u, 'experiment_rows': len(theirs), 'canonical_rows': len(mine), 'extra': len(extra),
                        'extra_exact_tie': tie, 'extra_best_pose_is_recent': recent_donor,
                        'extra_best_minus_recent_max': max(gaps, default=None),
                        'extra_best_minus_recent_min': min(gaps, default=None), 'extra_no_old': len(empty),
                        'no_old_examples': empty[:3]})
            print(json.dumps(out[-1]), flush=True)
            M.place_put(state, rows, run.next_state() if False else {**{k: v[rows] for k, v in state.items()},
                                                                       'seen': run.seen})
    Q.save('route_ties', out)


if __name__ == '__main__':
    main()

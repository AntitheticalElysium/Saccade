"""The context reading's route gap (12-03): on the DEV evaluator's streams, the experiment's route compiled as its
context pass compiles it (AlignedWrites.prepare_route: a Plans per microbatch, prefix routes copied, the stream's
history in RouteProvider.add) against PlaceMemory.route on the same sightings; for the rows only one side has, the
canonical best earlier score, the best recent score and whether any earlier pose is eligible. run/route_context.json."""
import copy
from types import SimpleNamespace

from . import parity as Q
import numpy as np
import torch

M, D, T3, X, DEV, P = Q.M, Q.D, Q.T3, Q.X, Q.DEV, Q.P
R = X.S.D.S.R


def main(chunks=2):
    saved = torch.load(T3.ROOT / T3.CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model_c, cfg_c = Q.canonical(saved, torch.load(Q.WEIGHTS, map_location='cpu', weights_only=False)['model'])
    place, loc = model_c.denoiser.place, model_c.denoiser.place.location
    E_ = T3.CFG['eval']
    eps = [e for e in D.load_split(cfg)['dev'] if e.T >= 256]
    eps = [eps[i] for i in np.random.default_rng(E_['seed']).choice(len(eps), size=E_['episodes'], replace=False)]
    streams = T3.PR.PosStreams(eps, Q.STREAMS, P, seed=E_['seed'], targets_offsets=D.frame_offsets(eps))
    mem = SimpleNamespace(code=T3.PL.load()['code'].W.detach(), window=place.window)
    router = X.S.D.S.Shards()
    router.mem = mem
    router.start(mem)
    previous, seen, out = {}, place.empty(Q.STREAMS, P, DEV)['seen'], []
    cells = loc.world.nonzero()[:, 0]
    for u in range(1, chunks + 1):
        chunk = streams.next(64)
        pos = torch.as_tensor(Q.positions(chunk, eps, cfg_c['memory']['sensor']), device=DEV)
        for mi, rows in enumerate(np.array_split(np.arange(Q.STREAMS), 2)):
            valid, uid, ts = chunk['valid'][rows], chunk['episode'][rows], chunk['ts'][rows]
            router.plans = R.Plans(np.arange(T3.M.N), DEV, mem.window)
            if mi in previous:
                router.prefix(previous[mi], {'valid': valid, 'episode': uid, 'ts': ts})
            router.add(mem, pos[rows], uid, ts, valid)
            router.plans.freeze(build_dense=False)
            previous[mi] = router.plans
            packet = router.plans.lookup(uid, ts, valid)
            g = lambda z: torch.as_tensor(z, device=DEV)
            new = torch.cat([g(uid)[..., None], g(ts)[..., None], pos[rows]], -1)[:, P:].masked_fill(~g(valid)[:, P:, None], -1)
            full = torch.cat([seen[rows], new], 1)
            sup, a = place.route(full, g(uid), g(ts), pos[rows], g(valid))
            mine = set(zip(*(z.tolist() for z in (a.lane, a.time, a.dst)))) if a is not None else set()
            theirs = set(zip(packet.coords[0].tolist(), packet.coords[1].tolist(), packet.coords[4].tolist())) if packet.rows else set()
            kinds = {'theirs_only': {}, 'mine_only': {}}
            for name, rowset in (('theirs_only', theirs - mine), ('mine_only', mine - theirs)):
                for lane, t, dst in rowset:
                    e = full[lane][(full[lane, :, 0] == int(uid[lane, t]))]
                    qt = int(ts[lane, t])
                    poses, inv = torch.unique(e[:, 2:], dim=0, return_inverse=True)
                    first = torch.full((len(poses),), 1 << 60, device=DEV).scatter_reduce(0, inv, e[:, 1], 'amin')
                    old = first <= qt - place.window - 1
                    if not old.any():
                        key = 'no_eligible_pose'
                    else:
                        d = int((cells == dst).nonzero()[0, 0])
                        q = loc.sightings(loc.phase(pos[rows][lane, t][None]))[0, d]
                        s = (loc.sightings(loc.phase(poses)) @ q / loc.W.shape[0]).amax(-1)
                        near = torch.zeros(len(poses), dtype=torch.bool, device=DEV)
                        near[inv[(e[:, 1] < qt) & (e[:, 1] >= qt - place.recent)]] = True
                        best, rival = s[old].max(), (s[near].max() if near.any() else torch.tensor(-9.0, device=DEV))
                        key = 'tie' if best == rival else ('below_null' if best <= place.null else
                                                           ('beaten_by_recent' if best < rival else 'canonical_would_route'))
                    kinds[name][key] = kinds[name].get(key, 0) + 1
            examples = sorted(theirs - mine)[:3]
            out.append({'chunk': u, 'microbatch': mi, 'theirs': len(theirs), 'mine': len(mine), 'shared': len(theirs & mine),
                        'kinds': kinds, 'examples_theirs_only': [(l, t, d, int(ts[l, t]), int(uid[l, t])) for l, t, d in examples],
                        'supported_frames': int(sup.sum())})
            print(out[-1], flush=True)
            keep = (full[..., :1] == g(uid)[:, None, -(P + place.window):]).any(-1) & (full[..., 0] >= 0)
            order = torch.sort((~keep).int(), dim=1, stable=True).indices
            kept = full.gather(1, order[..., None].expand(-1, -1, 4))[:, :int(keep.sum(1).max())]
            kept = kept.masked_fill(~keep.gather(1, order)[:, :kept.shape[1], None], -1)
            M.place_put({'seen': seen} if False else (box := {'seen': seen}), rows, {'seen': kept})
            seen = box['seen']
    Q.save('route_context', out)


if __name__ == '__main__':
    main()

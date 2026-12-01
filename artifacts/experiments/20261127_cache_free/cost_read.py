"""What each retrieval granularity costs (the user, 11-28: measure the cost). Real read queries and stored keys from
routing_geometry_probe's fixture (run/frame_scorer_fixture.pt: 91 queries, 4 heads, width 100 with the place, screen,
kind and bias columns; 82 tokens per stored frame), the bank repeated to the store size. One lane's 64-frame training
chunk scores the store at once (5,824 queries), as P1 would; the store sizes are the training frames' own (median 180,
mean 379, 90th percentile 1,030 and 99th 2,140 frames before the drawn one; episodes stop at 2,500).

Selection (no gradient, as in every design: the choice is discrete):
    token_topk   every older token scored at full resolution, the dense read's softmax per head summed over heads, top K
                 per query (the knn arms)
    frame_cell   every older token at full resolution, logsumexp per frame, mean over heads, top 2 frames per query
                 (granularity's cell vote; Codex's fused Triton kernel computes the same score, fused_frame_scorer.py)
    region_cell  compact keys: 11 pooled keys per stored frame (computed once, when the frame is written), every query
    region_block compact keys and one pooled query per block (12 groups): the cheapest form of the block route
The read of what was selected (forward + backward, the part that trains):
    read_tokens  each query attends over its own gathered K older tokens + the 2 recent frames + the null
    read_frames  each block's queries attend over the block's 2 older frames + the 2 recent frames + the null

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m artifacts.experiments.20261127_cache_free.cost_read
"""
import json
from time import perf_counter

import numpy as np
import torch

from .cache_free import OUT, DEV

FRAMES = 64                                                             # one lane's short chunk
READ_FRAMES = 8                                                         # the read bench: 8 frames per timing (64 ran out of memory)
SIZES = (180, 379, 1030, 2140)
REPEAT, WARM = 7, 2


def timed(fn):
    for _ in range(WARM):
        fn()
    t = []
    for _ in range(REPEAT):
        torch.cuda.synchronize(); a = perf_counter()
        fn()
        torch.cuda.synchronize(); t.append(perf_counter() - a)
    return float(np.median(t))


def main():
    fx = torch.load(OUT / 'frame_scorer_fixture.pt', map_location=DEV, weights_only=False)
    q0 = fx['q'][0].to(torch.bfloat16)                                  # [91, 4, 100]
    k0 = fx['k'][0].to(torch.bfloat16)                                  # [322, 82, 4, 100]
    nk = fx['null_key'].to(torch.bfloat16)                              # [4, 16]
    member = fx['member'].to(DEV).float()                               # [12, 91]
    nq, nh, E = q0.shape
    n = k0.shape[1]
    hd = nk.shape[-1]
    Q = q0[None].expand(FRAMES, -1, -1, -1).reshape(FRAMES * nq, nh, E).contiguous()
    region = torch.arange(n, device=DEV) * 11 // n                      # 11 pooled regions per stored frame (timing only)
    out = {'queries_per_chunk': FRAMES * nq, 'sizes': {}}
    for S in SIZES:
        reps = -(-S // k0.shape[0])
        Kb = k0.repeat(reps, 1, 1, 1)[:S].contiguous()                  # [S, 82, 4, 100]
        Kt = Kb.flatten(0, 1).permute(1, 2, 0).contiguous()             # [4, 100, S*82]
        Kr = torch.zeros(S, 11, nh, E, device=DEV, dtype=torch.bfloat16).index_add_(1, region, Kb) / 8
        Kr = Kr.flatten(0, 1).permute(1, 2, 0).contiguous()             # [4, 100, S*11]
        r = {}

        def token_topk(K):
            def f():
                for a in range(0, len(Q), 728):                         # 8 frames' queries at a time (memory)
                    q = Q[a:a + 728]
                    P = 0
                    for h in range(nh):
                        lg = (q[:, h] @ Kt[h]).float()
                        nl = (q[:, h, :hd] @ nk[h]).float()
                        m = torch.maximum(lg.amax(-1), nl)
                        e = (lg - m[:, None]).exp()
                        P = P + e / (e.sum(-1) + (nl - m).exp())[:, None]
                    P.topk(K, -1)
            return f

        def frame_cell():
            for a in range(0, len(Q), 728):
                q = Q[a:a + 728]
                R = 0
                for h in range(nh):
                    R = R + (q[:, h] @ Kt[h]).float().view(len(q), S, n).logsumexp(-1) / nh
                R.topk(2, -1)

        def region_cell():
            for a in range(0, len(Q), 728):
                q = Q[a:a + 728]
                R = 0
                for h in range(nh):
                    R = R + (q[:, h] @ Kr[h]).float().view(len(q), S, 11).logsumexp(-1) / nh
                R.topk(2, -1)

        def region_block():
            qb = torch.einsum('gq,fqhe->fghe', member, Q.view(FRAMES, nq, nh, E).float()).to(torch.bfloat16).flatten(0, 1)
            R = 0
            for h in range(nh):
                R = R + (qb[:, h] @ Kr[h]).float().view(len(qb), S, 11).logsumexp(-1) / nh
            R.topk(2, -1)
        for name, fn in (('token_topk_32', token_topk(32)), ('token_topk_164', token_topk(164)),
                         ('frame_cell', frame_cell), ('region_cell', region_cell), ('region_block', region_block)):
            r[name + '_ms_per_drawn_frame'] = 1e3 * timed(fn) / FRAMES
        out['sizes'][str(S)] = r
        print(S, {k: round(v, 3) for k, v in r.items()}, flush=True)
        del Kb, Kt, Kr
        torch.cuda.empty_cache()

    # the read of the selection, forward + backward, per drawn frame (READ_FRAMES frames per timing)
    rd = {}

    def read_tokens(K):
        Kq = torch.randn(READ_FRAMES * nq, 2 * n + K + 1, nh, E, device=DEV, dtype=torch.bfloat16)   # each query its own keys
        Vq = torch.randn(READ_FRAMES * nq, 2 * n + K + 1, nh, hd, device=DEV, dtype=torch.bfloat16)
        src = torch.randn(READ_FRAMES * nq, nh, E, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        def f():
            lg = torch.einsum('qhe,qkhe->qhk', src, Kq)
            o = torch.einsum('qhk,qkhd->qhd', lg.softmax(-1), Vq)
            o.float().square().mean().backward()
        return f

    def read_frames():
        G = member.shape[0]
        Kg = torch.randn(READ_FRAMES, G, 4 * n + 1, nh, E, device=DEV, dtype=torch.bfloat16)     # shared by a block
        Vg = torch.randn(READ_FRAMES, G, 4 * n + 1, nh, hd, device=DEV, dtype=torch.bfloat16)
        gid = member.argmax(0)
        src = torch.randn(READ_FRAMES, nq, nh, E, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        def f():
            k_, v_ = Kg[:, gid], Vg[:, gid]                             # [F, nq, keys, nh, *]
            lg = torch.einsum('fqhe,fqkhe->fqhk', src, k_)
            o = torch.einsum('fqhk,fqkhd->fqhd', lg.softmax(-1), v_)
            o.float().square().mean().backward()
        return f
    for name, fn in (('read_tokens_32', read_tokens(32)), ('read_tokens_164', read_tokens(164)), ('read_frames_2+2', read_frames())):
        rd[name + '_ms_per_drawn_frame'] = 1e3 * timed(fn) / READ_FRAMES
        torch.cuda.empty_cache()
    out['read'] = rd
    print({k: round(v, 3) for k, v in rd.items()}, flush=True)
    (OUT / 'cost_read.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()

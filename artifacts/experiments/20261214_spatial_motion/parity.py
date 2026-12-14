import torch
from saccade import train as T, model as M
from .common import origin, load, dump, OUT
from .spatial import installed, with_position


def main():
    torch.set_num_threads(2)
    torch.manual_seed(4212)
    cfg = T.load_cfg()
    den = M.M0(cfg).denoiser
    den.load_state_dict(
        {k[9:]: v for k, v in load(origin(73034) / "world.pt").items() if k.startswith("denoiser.")}
    )
    B, L = 2, 10
    den.eval()
    pose = torch.randint(-1, 2, (B, L, 2)).cumsum(1)
    fix = torch.randint(1, 8, (B, L, 2))
    uid = torch.ones(B, L, dtype=torch.long)
    valid = torch.ones_like(uid, dtype=torch.bool)
    a = torch.randint(0, 17, (B, L))
    code = torch.full_like(a, 27)
    parts = tuple(torch.randn(B, L, *s) for s in ((81, 16), (9, 64), (8,)))
    memory = torch.randn(B, L, den.K, 256), torch.randn(B, L, 81, M.Record.size(cfg))
    reads = {s: torch.zeros(B, L, M.NT, den.place.c) for s in range(4)}

    def ref(pos):
        return with_position(M.PlaceReads(den.place, reads), pos)

    with installed(), torch.no_grad():
        ans = den(parts, code, a, memory, fix, uid, valid, ref(pose))
        cache = den.new_cache()
        pieces = []
        err = 0.0
        for j in range(L):
            sl = slice(j, j + 1)
            cut = lambda x: x[:, sl]
            rd = with_position(None, cut(pose))
            kept = []
            one, kv = den.step(
                tuple(map(cut, parts)), cut(code), cut(a), tuple(map(cut, memory)), cut(fix), cache, kept, rd
            )
            gl = den.glimpse_step(cut(parts[1]), cut(code), cut(a), cut(fix), cache, kept, rd)
            err = max(err, float((gl - one[1]).abs().max()))
            pieces.append(one)
            cache = den.commit(cache, kv)
        rel = [float((torch.cat(p, 1) - r).norm() / r.norm()) for p, r in zip(zip(*pieces), ans)]
        assert max(rel) < 5e-5 and err < 5e-5, (rel, err)
        future = pose.clone()
        future[:, 6:] += 42
        changed = den(parts, code, a, memory, fix, uid, valid, ref(future))
        assert all(torch.equal(x[:, :6], y[:, :6]) for x, y in zip(ans, changed))
        uid[:, 5:] = 2
        with_reset = den(parts, code, a, memory, fix, uid, valid, ref(pose))
        prior = pose.clone()
        prior[:, :5] += 42
        alter = den(parts, code, a, memory, fix, uid, valid, ref(prior))
        assert all(torch.equal(x[:, 5:], y[:, 5:]) for x, y in zip(with_reset, alter))
        rd = ref(pose)
        assert torch.equal(rd.teacher(torch.tensor([False, True])).pos, pose[1:])
    with installed():
        den.train()
        grads = []
        for chk in (False, True):
            den.checkpoint = chk
            den.zero_grad()
            y = den(parts, code, a, memory, fix, uid, valid, ref(pose))
            sum(v.square().mean() for v in y).backward()
            grads.append(torch.cat([b.attn.qkv.weight.grad.flatten() for b in den.blocks if b.temporal]))
        assert torch.equal(*grads)
    result = dict(
        chunk_stream_relative=rel,
        glimpse_max=err,
        causal=True,
        reset=True,
        bootstrap_subset=True,
        checkpoint_gradient_equal=True,
    )
    dump(OUT / "parity.json", result)
    print(result)


if __name__ == "__main__":
    main()

"""Independent preflight of real trained policies with commands forced to the recorded trace."""

import sys, time
from context import D, TR, torch, np, save
import panel
from play import Player, Sight


def replay(tag, steps=72, n=16):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    tic = time.monotonic()
    cfg, m, actors, ck = panel.read(tag)
    source = [e for e in D.load_split(cfg)["dev"] if not e.world and e.T > steps]
    episodes = [source[i] for i in np.random.default_rng(771529).permutation(len(source))[:n]]
    c = [D.episode_fields(e) for e in episodes]
    x = torch.stack([item["observations"][:steps] for item in c]).cuda()
    y = torch.stack([item["actions_taken"][:steps] for item in c]).cuda()
    r = torch.stack([item["rewards"][:steps] for item in c]).cuda().float()
    pos = torch.as_tensor(
        np.stack([D.position(cfg["memory"]["sensor"], e, np.arange(steps)) for e in episodes]),
        device="cuda",
        dtype=torch.long,
    )
    assert not torch.count_nonzero(pos[:, 0])
    done = torch.zeros(n, device="cuda", dtype=torch.bool)
    results = dict(episodes=[e.key for e in episodes], steps=steps, agents={}, summary={})
    with torch.no_grad(), TR.autocast(torch.device("cuda"), cfg):
        looks = None
        for name, actor in actors.items():
            sight = Sight(m, ck)
            body = Player(m, cfg, actor, sight, n, steps, seed=1308, entries=8192)
            p = []
            print("checking", name, round(time.monotonic() - tic, 2), flush=True)
            for t in range(steps):
                try:
                    act, log, ix, state = body.advance(
                        x[:, t],
                        r[:, t - 1] if t else torch.zeros_like(r[:, 0]),
                        done,
                        pos[:, t],
                        forced=y[:, t],
                        verify=True,
                    )
                except Exception:
                    print("error at", name, t, body.errors[-1:] if body.errors else [], flush=True)
                    raise
                p.append(ix)
                assert torch.equal(act, y[:, t]) and torch.isfinite(log).all() and torch.isfinite(state).all()
            if looks is None:
                looks = torch.stack(p)
            else:
                torch.testing.assert_close(looks, torch.stack(p), rtol=0, atol=0)
            key = np.array(body.errors)
            assert len(key) == steps
            observed = body.st
            val, present = observed.split(body.f, slice(8, steps + 7))
            assert torch.equal(val["executed"].long().argmax(-1) - 1, y[:, :-1])
            assert present["executed"].all()
            assert torch.equal(val["moved"][:, 1:].float(), (pos[:, 1 : steps - 1] - pos[:, : steps - 2]).float())
            results["agents"][name] = key
            results["summary"][name] = key.max(0)
            print("ok", name, key.max(0), round(time.monotonic() - tic, 1), flush=True)
            del body, sight
    save(tag + "_live_verification", results)


if __name__ == "__main__":
    replay(sys.argv[1])

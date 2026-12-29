"""Effective cost of one motor update after the shared context and factual offers are ready.
Only one actor at a time, fixed input, randomized within each round. No optimizer steps.
"""

from context import TR, E, torch, np, save
from policy import C
from panel import read
import time, sys


def trial(tag, rounds=16):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.84)
    cfg, net, nets, ck = read(tag)
    f = net.denoiser.place.fields
    device = next(net.parameters()).device
    eps = E.games(cfg)[1]
    keep = cfg["motor"]["entries"]
    # One complete preceding history and a real query window. The policy
    # gets its own prior temporal keys from the preceding window too.
    with torch.no_grad(), TR.autocast(device, cfg):
        obs, store = E.lived(net, cfg, eps, 1)
        store.rekey(f, store.t)
        t = 1280
        seen = E.Window(net, cfg, obs, store, 0, t).seen
        last = E.Window(net, cfg, obs, store, 0, t - 64).seen
        for mo in nets.values():
            mo.entries = keep
        sampled = torch.Generator(device).manual_seed(9)
        history = C.Offers(nets["packed"], f, store, last, sampled)
        past = {k: mo.decide(f, last, history.for_motor(mo)).memory for k, mo in nets.items()}
        del last, history
        offers = C.Offers(nets["packed"], f, store, seen, sampled)
        true = obs["c"]["action"][:, t : t + 64]
        # Time the differentiation path only. These actions are never
        # used for an update or reported as demonstration performance.
        assert true.shape == (1, 64) and offers.k.shape[1] == keep + 1
    rows = {k: [] for k in nets}
    rng = np.random.default_rng(61228)
    for r in range(-4, rounds):
        for key in rng.permutation(list(nets)).tolist():
            mo = nets[key].requires_grad_(True).train()
            start, mid, stop = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            tic = time.monotonic()
            start.record()
            with TR.autocast(device, cfg):
                z = mo.decide(f, seen, offers.for_motor(mo), past[key])
                loss = torch.nn.functional.cross_entropy(z.logits.flatten(0, 1), true.flatten())
            mid.record()
            loss.backward()
            stop.record()
            stop.synchronize()
            wall = time.monotonic() - tic
            peak = torch.cuda.max_memory_allocated() - base
            if r >= 0:
                rows[key].append([start.elapsed_time(mid), mid.elapsed_time(stop), wall * 1000.0, peak / 2**20])
            assert mo.whole.weight.grad is not None
            mo.zero_grad(set_to_none=True)
            del z, loss
    out = dict(
        steps=64,
        entries=keep,
        rounds=rounds,
        units=["forward_ms", "backward_ms", "wall_ms", "extra_peak_mib"],
        rows=rows,
        means={k: np.mean(z, 0) for k, z in rows.items()},
    )
    for k, v in out["means"].items():
        print(k, np.round(v, 2), flush=True)
    save(tag + "_timing", out)


if __name__ == "__main__":
    trial(sys.argv[1])

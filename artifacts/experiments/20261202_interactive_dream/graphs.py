"""The interactive dream loop with CUDA graphs (P1.5, batch 1): same computation, fewer launches.

Every deterministic stage of probe.step is captured once (the coarse ladder, the glimpse cascade, the context commit,
record + embedding + outcome features, the belief step, the display decode) and replayed on static buffers. The random
draws stay outside the graphs, in probe.step's order, so the graph loop must equal the eager loop bit for bit. Two
experiment-local substitutions make the stages capturable: the temporal position is a device tensor (Denoiser.step
reads cache['t'] with float()), and Mamba-3 runs the fixed one-segment layout of 20261123_step_costs.streaming_perf
(exact on its checked shapes; no episode start inside a dream).

    MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261202_interactive_dream.graphs
"""
import importlib
import json
import time

import numpy as np
import torch

from saccade import chooser as CH, model as M, train as TR

from .probe import CKPT, DEV, OUT, PREFIX, ROOT, load, prefix, render, warm_state

SP = importlib.import_module('artifacts.experiments.20261123_step_costs.streaming_perf')


def step_tensor_t(self, x, code, prev_action, memory, fix, cache, keep=None):
    """Denoiser.step with the temporal position read from a device tensor (the only change)."""
    tok, ang = self.embed(x, memory, fix)
    c = self.conds(code, prev_action)
    ang_t = cache["t"].float().reshape(1, 1, 1).expand(tok.shape[0], 1, 1) * self.f_time
    new, i = [], 0
    for blk in self.blocks:
        if blk.temporal:
            tok, kv = blk(tok, c, ang_t, None, cache["kv"][i], self.phys)
            new.append(kv)
            if keep is not None:
                keep.append(kv)
            i += 1
        else:
            tok, pkv = blk(tok, c, ang, None, None, self.phys)
            if keep is not None:
                keep.append(pkv)
    return self.head(tok, c), new


def glimpse_tensor_t(self, g, code, prev_action, fix, cache, kept):
    """Denoiser.glimpse_step with the temporal position read from a device tensor (the only change)."""
    cells = M.window(fix)
    tok = self.inp[1](g) + self.pos[cells] + self.kind[1]
    ang = torch.cat([(cells % M.GRID)[..., None] * self.f_space, (cells // M.GRID)[..., None] * self.f_space], -1)
    c = self.cond(code, prev_action)
    ang_t = cache["t"].float().reshape(1, 1, 1).expand(tok.shape[0], 1, 1) * self.f_time
    i = j = 0
    for blk in self.blocks:
        if blk.temporal:
            tok, i, j = blk(tok, c, ang_t, None, cache["kv"][i], pkv=kept[j])[0], i + 1, j + 1
        else:
            tok, j = blk(tok, c, ang, pkv=kept[j])[0], j + 1
    shift, scale = self.final_mod(torch.nn.functional.silu(c)).unsqueeze(2).chunk(2, -1)
    return self.out[1](self.final_norm(tok) * (1 + scale) + shift)


class Loop:
    """probe.step split at its random draws. `graphs` False runs every stage eagerly (the parity reference)."""

    def __init__(self, model, cfg, state, dims, graphs):
        self.model, self.cfg, self.den, self.dims = model, cfg, model.denoiser, dims
        cache, carry, bp, st = state
        assert cache['kv'][0][0].shape[0] == 1 and cache['kv'][0][0].shape[1] == self.den.window
        self.kv = [(k.clone(), v.clone()) for k, v in cache['kv']]
        self.t = torch.tensor(cache['t'], device=DEV)
        self.carry = tuple(type(c)(*(x.clone() for x in vars(c).values())) for c in carry)
        self.bp, self.st = bp.clone(), st.clone()
        self.pa, self.act = torch.zeros(1, 1, dtype=torch.long, device=DEV), torch.zeros(1, 1, dtype=torch.long, device=DEV)
        ladder, e, d = M.shortcut_ladder(cfg)
        k = self.den.k_max
        self.ladder, self.e, self.d, self.k = ladder, e, d, k
        self.clamp = cfg['perception']['periphery']['tanh_clamp']
        self.tc = cfg['edm']['shortcut']['context_signal']
        z = lambda shp: torch.zeros(shp, device=DEV)
        self.p0, self.v0 = z((1, 1, *dims[0])), z((1, 1, *dims[2]))          # draws, written before each replay
        self.np_, self.nv, self.ng = z((1, 1, *dims[0])), z((1, 1, *dims[2])), z((1, 1, *dims[1]))
        self.cp, self.cg, self.cv = z((1, 1, *dims[0])), z((1, 1, *dims[1])), z((1, 1, *dims[2]))
        self.fix = torch.full((1, 1, 2), 4, dtype=torch.long, device=DEV)
        self.reward, self.done = z((1,)), torch.zeros(1, dtype=torch.bool, device=DEV)
        self.stages = {name: getattr(self, name) for name in ('coarse', 'fine', 'commit', 'features', 'advance', 'show')}
        self.coarse_out = self.fine_out = self.features_out = None
        if graphs:                                                       # in order: each stage reads the previous ones'
            for name in list(self.stages):                               # static outputs
                self.stages[name] = self.capture(self.stages[name])
                out = self.stages[name]()
                if name in ('coarse', 'fine', 'features'):
                    setattr(self, f'{name}_out', out)

    def capture(self, fn):
        graph, out = SP.capture(lambda: fn())
        return lambda: (graph.replay(), out)[1]

    def memory(self):
        return (self.model.belief.memory(self.bp), self.st[:, None])

    def move(self, z, x, tau):
        return z + (x.float().clamp(-self.clamp, self.clamp) - z) / (1 - tau) * self.d

    def code(self, s_, e_):
        return torch.full((1, 1), M.shortcut_code(s_, e_, self.k), device=DEV)

    def cache(self):
        return {'t': self.t, 'kv': self.kv}

    def coarse(self):
        with TR.autocast(DEV, self.cfg):
            p, v = self.p0, self.v0
            g0 = torch.zeros((1, 1, *self.dims[1]), device=DEV)
            fix0 = torch.full((1, 1, 2), 4, dtype=torch.long, device=DEV)
            for s_, tau in self.ladder:
                out, _ = self.den.step((p, g0, v), self.code(s_, self.e), self.pa, self.memory(), fix0, self.cache())
                p, v = self.move(p, out[0], tau), self.move(v, out[2], tau)
            return p, v

    def fine(self):
        with TR.autocast(DEV, self.cfg):
            p, v = self.coarse_out
            k, tc = self.k, self.tc
            pc, vc = (1 - tc / k) * self.np_ + tc / k * p, (1 - tc / k) * self.nv + tc / k * v
            g, kept = self.ng, []
            for i, (s_, tau) in enumerate(self.ladder):
                if i == 0:
                    xg = self.den.step((pc, g, vc), (self.code(tc, k.bit_length() - 1), self.code(s_, self.e)), self.pa,
                                       self.memory(), self.fix, self.cache(), kept)[0][1]
                else:
                    xg = self.den.glimpse_step(g, self.code(s_, self.e), self.pa, self.fix, self.cache(), kept)
                g = self.move(g, xg, tau)
            return g

    def commit(self):
        with TR.autocast(DEV, self.cfg):
            p, v = self.coarse_out
            g = self.fine_out
            tau = self.tc / self.k
            xs = ((1 - tau) * self.cp + tau * p, (1 - tau) * self.cg + tau * g, (1 - tau) * self.cv + tau * v)
            code = torch.full((1, 1), M.shortcut_code(self.tc, self.k.bit_length() - 1, self.k), device=DEV)
            _, new = self.den.step(xs, code, self.pa, self.memory(), self.fix, self.cache())
            return self.den.commit(self.cache(), new)

    def features(self):
        with TR.autocast(DEV, self.cfg):
            p, v = self.coarse_out
            first = torch.zeros(1, 1, dtype=torch.bool, device=DEV)
            _, st_ = self.model.record.scan(self.model.record.input(p, self.fine_out, self.fix), first, self.st)
            e_z = self.model.belief.percept_embed(M.Percept(p, self.fine_out, v, self.fix), st_)
            return st_, e_z, self.model.outcome.features(self.bp[:, 0], e_z[:, 0]).float()

    def advance(self):
        with TR.autocast(DEV, self.cfg):
            e_z = self.features_out[1]
            return self.model.belief(self.model.belief.tokens(e_z, self.reward[:, None], self.done[:, None], self.act),
                                     self.carry)

    def show(self):
        with TR.autocast(DEV, self.cfg):
            p, v = self.coarse_out
            return render(self.model, self.bp[:, 0], p[:, 0], self.fine_out[:, 0], v[:, 0], self.fix[:, 0])

    @torch.no_grad()
    def frame(self, action, gen, clock=None):
        """One self-fed frame; draws in probe.step's order. Returns the display image (host uint8)."""
        tick = lambda name: clock(name) if clock else None
        self.act.copy_(action)
        self.p0.copy_(torch.randn(self.p0.shape, device=DEV, generator=gen))
        self.v0.copy_(torch.randn(self.v0.shape, device=DEV, generator=gen))
        self.coarse_out = self.stages['coarse']()
        tick('coarse')
        self.fix.copy_(CH.CENTRES.to(DEV)[torch.randint(49, (1,), device=DEV, generator=gen)][:, None])
        for buf in (self.np_, self.nv, self.ng):
            buf.copy_(torch.randn(buf.shape, device=DEV, generator=gen))
        self.fine_out = self.stages['fine']()
        tick('fine')
        for buf in (self.cp, self.cg, self.cv):
            buf.copy_(torch.randn(buf.shape, device=DEV, generator=gen))
        committed = self.stages['commit']()
        tick('commit')
        self.features_out = self.stages['features']()
        h = self.features_out[2]
        with TR.autocast(DEV, self.cfg):
            self.reward.copy_(self.model.outcome.sample_reward(h, gen))
            self.done.copy_(torch.rand(1, device=DEV, generator=gen) > self.model.outcome.cont_logit(h, self.reward).float().sigmoid())
        tick('features_outcome')
        y, carry = self.stages['advance']()
        image = self.stages['show']()
        out = image.cpu().numpy()[0]
        tick('advance_show')
        for (k0, v0), (k1, v1) in zip(self.kv, committed['kv']):
            k0.copy_(k1), v0.copy_(v1)
        self.t.copy_(committed['t'])
        for c0, c1 in zip(self.carry, carry):
            for a, b in zip(vars(c0).values(), vars(c1).values()):
                a.copy_(b)
        self.bp.copy_(y[:, 1:2])
        self.st.copy_(self.features_out[0][:, 0])
        self.pa.copy_(action)
        tick('state_copy')
        return out


def trace_loop(loop, gen):
    """The state after a Loop frame, cloned (graph outputs are overwritten by the next replay)."""
    p, v = loop.coarse_out
    row = dict(p=p, g=loop.fine_out, v=v, fix=loop.fix, reward=loop.reward, done=loop.done, bp=loop.bp, st=loop.st)
    for i, (k, v_) in enumerate(loop.kv):
        row[f'k{i}'], row[f'v{i}'] = k, v_
    for i, c in enumerate(loop.carry):
        for name, x in vars(c).items():
            row[f'carry{i}_{name}'] = x
    return {k: x.detach().clone() for k, x in row.items()}


def trace_native(state, z, fix, reward, done):
    cache, carry, bp, st = state
    row = dict(p=z[0], g=z[1], v=z[2], fix=fix, reward=reward, done=done, bp=bp, st=st)
    for i, (k, v_) in enumerate(cache['kv']):
        row[f'k{i}'], row[f'v{i}'] = k, v_
    for i, c in enumerate(carry):
        for name, x in vars(c).items():
            row[f'carry{i}_{name}'] = x
    return {k: x.detach().clone() for k, x in row.items()}


@torch.no_grad()
def main(steps_list=(1, 2, 4, 8), warm=20, timed=300, parity=64):
    """Parity first (Codex, 12-02): every sampled percept, fixation, reward, termination, temporal K/V, Mamba carry,
    belief, record state and the generator's state must equal the native eager loop's, frame by frame, before a mode
    is timed. Then native eager, split eager and graph replay are timed from the same start, each frame ending in a
    synchronisation after its state copies."""
    from .probe import Clock as PClock, step as native_step
    model, cfg = load()
    _, chunk = prefix(cfg)
    original = (M.Denoiser.step, M.Denoiser.glimpse_step, M.FunctionalMamba3.forward)
    report = {'gpu': torch.cuda.get_device_name(), 'checkpoint': str(CKPT.relative_to(ROOT)), 'torch': torch.__version__,
              'parity_frames': parity, 'warm': warm, 'timed': timed}
    for K in steps_list:
        c = dict(cfg, edm=dict(cfg['edm'], sampler=dict(cfg['edm']['sampler'], steps=K)))
        start = warm_state(model, c, chunk, PREFIX)
        cache, carry, bp, st, dims, _, _ = start
        assert cache['kv'][0][0].shape[1] == model.denoiser.window, 'the real start fills the temporal window'
        c['_dims'] = dims
        actions = torch.as_tensor(np.random.default_rng(K).integers(17, size=(warm + max(timed, parity), 1, 1)), device=DEV)
        res = {}

        def run_native(n, seed, record=False, clock=False):
            state, pa = [cache, carry, bp, st], torch.zeros(1, 1, dtype=torch.long, device=DEV)
            gen = torch.Generator(device=DEV).manual_seed(seed)
            rows, times = [], []
            for i in range(n):
                tick = time.perf_counter()
                state, _, (z, fix, reward, done) = native_step(model, c, state, actions[i], pa, gen, PClock(False))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - tick)
                pa = actions[i]
                if record:
                    rows.append(trace_native(state, z, fix, reward, done))
            return rows, times, gen.get_state()

        reference, _, ref_rng = run_native(parity, 1000 + K, record=True)
        _, times, _ = run_native(warm + timed, 7 + K)
        t_ = np.array(times[warm:])
        res['native_eager'] = {'median_ms': 1000 * float(np.median(t_)), 'p95_ms': 1000 * float(np.percentile(t_, 95)),
                               'fps_median': 1 / float(np.median(t_))}
        M.Denoiser.step, M.Denoiser.glimpse_step = step_tensor_t, glimpse_tensor_t
        M.FunctionalMamba3.forward = SP.fixed_forward
        try:
            for mode in ('split_eager', 'cuda_graphs'):
                loop = Loop(model, c, (cache, carry, bp, st), dims, graphs=(mode == 'cuda_graphs'))
                gen = torch.Generator(device=DEV).manual_seed(1000 + K)
                mismatches = {}
                for i in range(parity):
                    loop.frame(actions[i], gen)
                    row = trace_loop(loop, gen)
                    for key, x in reference[i].items():
                        y = row[key].reshape(x.shape) if key in ('fix', 'reward', 'done', 'bp') else row[key]
                        if not torch.equal(x, y.to(x.dtype)):
                            mismatches.setdefault(key, []).append(i)
                rng_equal = bool(torch.equal(gen.get_state(), ref_rng))
                exact = not mismatches and rng_equal
                res[mode] = {'parity_exact': exact, 'rng_state_equal': rng_equal,
                             'mismatched_fields_first_frame': {k: v[0] for k, v in mismatches.items()}}
                if exact:                                                # timed only when it computes the same thing
                    del loop
                    loop = Loop(model, c, (cache, carry, bp, st), dims, graphs=(mode == 'cuda_graphs'))
                    gen = torch.Generator(device=DEV).manual_seed(7 + K)
                    times = []
                    for i in range(warm + timed):
                        tick = time.perf_counter()
                        loop.frame(actions[i], gen)
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - tick)
                    t_ = np.array(times[warm:])
                    res[mode].update(median_ms=1000 * float(np.median(t_)), p95_ms=1000 * float(np.percentile(t_, 95)),
                                     fps_median=1 / float(np.median(t_)))
                del loop
                torch.cuda.empty_cache()
        finally:
            M.Denoiser.step, M.Denoiser.glimpse_step, M.FunctionalMamba3.forward = original
        res['peak_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
        report[f'K{K}'] = res
        print(K, json.dumps(res), flush=True)
    (OUT / 'graphs.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()

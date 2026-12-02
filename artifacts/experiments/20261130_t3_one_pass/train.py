"""One scored denoiser pass with layerwise T3 writes outside checkpoint replay."""

from contextlib import nullcontext
import importlib
import inspect
import json
from pathlib import Path
import sys
import textwrap

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
P = importlib.import_module('artifacts.experiments.20261129_t3_aligned_cost.train_cost')
T3 = P.T3
M = T3.M
HERE = Path(__file__).resolve().parent


def split_attention():
    """Reuse the exact attention and adaptive normalization in Block.forward."""
    src = textwrap.dedent(inspect.getsource(M.Block.forward))
    boundary = '    if isinstance(c, tuple):\n        x = x + grp(a,'
    assert src.count(boundary) == 1
    src = src.split(boundary)[0]
    src += '''    if isinstance(c, tuple):
        return x + grp(a, lambda t, j: t * pick(2, j)), ((sh2, sc2, g2), mg[3:])
    return x + g1 * a, (sh2, sc2, g2)
'''
    ns = dict(vars(M))
    exec(compile(src, M.__file__, 'exec'), ns)
    return ns['forward']


ATTENTION = split_attention()


def feedforward(block, x, mods):
    if len(mods) == 2:
        def group(z, fn):
            return torch.cat([fn(z[:, :, :M.N], 0), fn(z[:, :, M.N:M.N + M.G], 1),
                              fn(z[:, :, M.N + M.G:], 0)], 2)
        h = group(block.n2(x), lambda z, j: z * (1 + mods[j][1]) + mods[j][0])
        return x + group(block.mlp(h), lambda z, j: z * mods[j][2])
    sh, sc, gate = mods
    return x + gate * block.mlp(block.n2(x) * (1 + sc) + sh)


class OnePass(P.CompactCarry):
    def empty(self, n):
        st = super().empty(n)
        st['pend_scale'] = torch.ones_like(st['pend_ok'], dtype=torch.float32)
        return st

    def weight(self, i, vals):
        return super().weight(i, vals) * self.run['extended_scale']

    def read_tokens(self, i, values, run, ctx):
        return self.tokens(values.unflatten(-1, (T3.SLOTS, self.c)), run['fix'])

    def scored(self, den, inputs, code, action, memory, fix, episode, valid, ctx, bootstrap):
        ramp_a, ramp_b = self.sc['ramp']
        k = den.k_max
        physical = (code[0] if isinstance(code, tuple) else code) % (k + 1)
        scale = ramp_a * (physical.float() / k) + ramp_b
        p = T3.CTX_P
        js = valid.shape[1] - p
        state = ctx['state']
        run = {'mode': 'one_pass', 'state': state, 'pos': ctx['pos'], 'fix': fix,
               'uid': episode, 'valid': valid, 'rvalid': valid, 'js': js,
               'reads': [None] * len(self.banks), 'bank': [None] * len(self.banks),
               'extended_scale': torch.cat([state['pend_scale'], scale[:, p:]], 1),
               'capture_read_factors': bool(ctx.get('route') and ctx['route'].rows)}
        if hasattr(self, 'prepare_scored'):
            self.prepare_scored(run,ctx)
        self.run = run
        tokens, ang = den.embed(inputs, memory, fix)
        cond = den.conds(code, action)
        window, time = den._window(tokens.shape[1], episode, valid, tokens.device)
        time = time.expand(tokens.shape[0], -1, -1)
        teacher_batch = int(bootstrap.sum()) if bootstrap is not None else 0
        for i, block in enumerate(den.blocks):
            args = (time, window) if block.temporal else (ang, None)
            def body(z, module=block, spatial=args, i=i):
                h, mods = ATTENTION(module, z, cond, *spatial, phys=den.phys)
                if run['reads'][i] is None:
                    # The bank has no gradient into h. Save its own adjoint
                    # tensors independently of this block's recomputation.
                    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda t: t):
                        r = self.layer(i, h[:, :, :T3.NT].detach(), run)
                        r = self.read_tokens(i, r, run, ctx)
                        batch_reads = {len(inputs[0]): r}
                        if 0 < teacher_batch < len(inputs[0]):
                            batch_reads[teacher_batch] = r[bootstrap].detach()
                        run['reads'][i] = batch_reads
                reads = run['reads'][i][len(inputs[0])]
                bank = self.banks[i]
                residual = (bank.gate * bank.out(reads.to(h.dtype))).to(h.dtype)
                h = torch.cat([h[:, :, :T3.NT] + residual, h[:, :, T3.NT:]], 2)
                return feedforward(module, h, mods)
            if den.checkpoint and den.training:
                tokens = checkpoint(body, tokens, use_reentrant=False)
            else:
                tokens = body(tokens)
        run['mode'] = 'train'
        new = self.next_state(run)
        new['pend_scale'] = scale[:, js-self.window:]
        with ctx.get('profile_section', nullcontext)('carry_out'):
            dest = ctx.get('carry_destination')
            if dest is None:
                run['new_state'] = {key: val.cpu() for key, val in new.items()}
            else:
                for key, val in new.items():
                    dest[key].copy_(val)
        for layer in run['bank']:
            for key in ('keys', 'q', 'vals', 'euid', 'read_factors'):
                layer.pop(key, None)
        run.pop('state')
        ctx.pop('state')
        ctx['run'] = run
        return den.head(tokens, cond)

    def shortcut_pass(self, inner, den, ctx, x0, act, mem, fix, ep, valid, sc, boot, *a, **kw):
        def run(*args):
            if 'run' not in ctx:
                return self.scored(den, *args, ctx, boot)
            return den(*args)
        return inner(run, x0, act, mem, fix, ep, valid, sc, boot, *a, **kw)


def run(steps, updates, warm, kind):
    T3.OUT = HERE / 'run' / kind
    start = T3.ROOT / 'artifacts/experiments/20261128_t3_finetune/run/model_3000.pt'
    def install(model, cfg):
        if kind == 'clean':
            result = P.install_compact(model, cfg)
        else:
            result = T3.install(model, cfg, memory_factory=OnePass)
        if warm:
            state = torch.load(start, map_location='cpu', mmap=True, weights_only=False)
            model.load_state_dict(state['model'])
        return result
    times = T3.train(updates=updates, steps=steps, saves=[updates] if warm else [],
                     smoke=updates <= 4, label=kind, install_fn=install)
    data = {'steps': steps, 'updates': updates, 'seconds_per_update': float(np.mean(times[1:])),
            'peak_gib': torch.cuda.max_memory_allocated()/2**30}
    (HERE/f'{kind}_{steps}_{updates}.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(data), flush=True)


if __name__ == '__main__':
    run(int(ARGS[0]), int(ARGS[1]), ARGS[2] == 'warm', ARGS[3])

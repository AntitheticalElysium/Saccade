"""P1.5 continuation in the T3 harness, with a shared place-addressed bank."""

import importlib
from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .ridge import Geometry, Values


T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HASH = importlib.import_module('artifacts.experiments.20261128_hash_finetune.hash')
HERE = Path(__file__).resolve().parent


class Bank(nn.Module):
    def __init__(self, den, c, in_width):
        super().__init__()
        init = T3.Bank(in_width, den.W, c, T3.CFG['memory'])
        self.phi_v, self.out, self.gate = init.phi_v, init.out, init.gate


class Memory(T3.Memory):
    def __init__(self, den, cfg):
        nn.Module.__init__(self)
        parts = T3.PL.load()
        self.place = HASH.HaSH(SimpleNamespace(W=den.W, blocks=[]), parts)
        self.c = T3.CFG['memory']['value_channels']
        self.window, self.width = den.window, den.W
        assert self.window == T3.CFG['memory']['window']
        self.lag = self.window + 1
        self.dv = T3.SLOTS * self.c
        self.sc = dict(cfg['edm']['shortcut'])
        self.banks = nn.ModuleList([Bank(den, self.c, 2 * self.place.Wc.shape[0]) for _ in den.blocks])
        self.foreign_prefix = {}
        self.run = None

    def empty(self, n):
        place, c, nb, lag = self.place, self.c, len(self.banks), self.lag
        dev = place.cells.device
        p = torch.eye(place.Nh, device=dev, dtype=torch.float64) / place.eps2
        return {'P': p.expand(n, -1, -1).contiguous(),
                'uid': torch.full((n,), -1, device=dev, dtype=torch.long),
                'mapping': torch.full((n, place.Nh), -1, device=dev, dtype=torch.long),
                'n_features': torch.zeros(n, device=dev, dtype=torch.long),
                'W': torch.zeros(n, nb, place.Nh, c, device=dev),
                'pend_read': torch.zeros(n, nb, T3.CTX_P, place.nW, c, device=dev),
                'pend_h': torch.zeros(n, nb, lag, T3.NT, self.width, device=dev, dtype=torch.bfloat16),
                'pend_pos': torch.zeros(n, lag, 2, device=dev, dtype=torch.long),
                'pend_fix': torch.ones(n, lag, 2, device=dev, dtype=torch.long),
                'pend_uid': torch.full((n, lag), -1, device=dev, dtype=torch.long),
                'pend_ok': torch.zeros(n, lag, device=dev, dtype=torch.bool)}

    @torch.autocast('cuda', enabled=False)
    def compile_geometry(self, run, query_pos, query_valid, src=None):
        p = T3.CTX_P
        state, pos, uid, ok = run['state'], run['pos'], run['uid'], run['valid']
        if src is not None:
            state = {name: state[name][src] for name in ('P', 'uid', 'mapping', 'n_features', 'pend_pos', 'pend_ok', 'pend_uid')}
            pos, uid, ok = pos[src], uid[src], ok[src]
        steps = pos.shape[1] - p
        donor_pos = torch.cat((state['pend_pos'], pos[:, p:]), 1)[:, :steps]
        donor_uid = torch.cat((state['pend_uid'], uid[:, p:]), 1)[:, :steps]
        donor_ok = torch.cat((state['pend_ok'], ok[:, p:]), 1)[:, :steps]
        wrote = donor_ok & ok[:, p:] & (donor_uid == uid[:, p:])
        both = torch.cat((donor_pos, query_pos[:, p:]), 1)
        poses, remap = torch.unique(both.flatten(0, 1), dim=0, return_inverse=True)
        ids, keys = self.place.code(poses)
        write, read = remap.reshape(len(pos), 2 * steps).split(steps, 1)
        # Training gets a private GPU copy of the host carry. Evaluation needs
        # its original carry for the foreign-memory intervention.
        compiler = Geometry(self.place, state, inplace=run['grad'] or src is not None)
        scan, next_geo = compiler.compile(donor_pos, ids, keys, write, read, wrote,
                                          uid[:, p:], ok[:, p:], query_valid[:, p:])
        return scan, next_geo, wrote

    def prepare_context(self, run):
        run['scan'], run['next_geo'], run['wrote'] = self.compile_geometry(run, run['pos'], run['valid'])
        fix, state = run['fix'], run['state']
        run['extended_fix'] = torch.cat((state['pend_fix'], fix[:, T3.CTX_P:]), 1)

    def as_slots(self, r):
        slots = r.new_zeros(*r.shape[:-2], T3.SLOTS, self.c)
        slots[..., self.place.cells, :] = r
        return slots

    def layer(self, i, h, run):
        state = run['state']
        ext = torch.cat((state['pend_h'][:, i].to(h.dtype), h[:, T3.CTX_P:]), 1)
        full = self.value(i, ext, run['extended_fix'])
        n = run['js']
        value = full[:, :n].unflatten(-1, (T3.SLOTS, self.c))[:, :, self.place.cells]
        read, w = Values.apply(value, state['W'][:, i], run['scan'])
        joined = torch.cat((state['pend_read'][:, i], read), 1)
        run['bank'][i] = {
            'wts': F.pad(torch.ones_like(run['wrote'], dtype=torch.float32), (0, T3.CTX_P + self.window), value=1),
            'wrote': F.pad(run['wrote'], (0, T3.CTX_P + self.window)),
            'W': w, 'pend_read': read[:, -T3.CTX_P:].detach().contiguous(),
            'pend_h': h[:, -self.lag:].to(torch.bfloat16).clone(),
        }
        if not run['grad']:
            # Use the evaluator's original archive indexing for donor-value controls.
            lead = T3.CTX_P + self.window - self.lag
            run['bank'][i].update(vals=F.pad(full, (0, 0, lead, 0)), payload=value)
        return self.as_slots(joined).flatten(2)

    def next_state(self, run):
        banks = run['bank']
        carry = run.pop('next_geo')
        for k in ('W', 'pend_read', 'pend_h'):
            carry[k] = torch.stack([b.pop(k) for b in banks], 1)
        for k, field in [('pend_pos', 'pos'), ('pend_fix', 'fix'), ('pend_uid', 'uid'), ('pend_ok', 'valid')]:
            carry[k] = run[field][:, -self.lag:].detach()
        if run['grad']:
            # The harness moves carry to host before backward. The value
            # adjoints retain only the shared, compact coefficient sequence.
            run['state'].pop('P')
        del run['scan']
        return carry

    def comparison_reads(self, run, fix):
        src = run['foreign']
        scan, _, _ = self.compile_geometry(run, run['pos'], run['valid'], src=src)
        state = run['state']
        prefix = self.foreign_prefix.get(run['microbatch'])
        reads = {'memory': [], 'empty': [], 'foreign': []}
        cached = []
        for i, bank in enumerate(run['bank']):
            real = run['reads'][i][fix.shape[0]]
            value, _ = Values.apply(bank['payload'][src], state['W'][src, i], scan)
            prior = torch.zeros_like(state['pend_read'][:, i]) if prefix is None else prefix[i]
            foreign = self.tokens(self.as_slots(torch.cat((prior, value), 1)), fix)
            reads['memory'].append(real)
            reads['empty'].append(torch.zeros_like(real))
            reads['foreign'].append(foreign)
            cached.append(value[:, -T3.CTX_P:].contiguous())
        self.foreign_prefix[run['microbatch']] = cached
        return reads


def install(model, cfg):
    return T3.install(model, cfg, memory_factory=Memory)


if __name__ == '__main__':
    T3.OUT = HERE / 'run'
    command = sys.argv[1]
    if command == 'train':
        T3.train(install_fn=install)
    elif command == 'smoke':
        T3.train(updates=4, smoke=True, label='smoke', saves=[], install_fn=install)
    elif command == 'smoke-base':
        T3.train(updates=1, smoke=True, memory_on=False, label='smoke_base', saves=[], install_fn=install)
    elif command in ('eval', 'eval-smoke'):
        if command == 'eval-smoke':
            T3.CFG['eval']['chunks'] = 3
        T3.evaluate(sys.argv[2], sys.argv[3], install_fn=install)
    else:
        raise ValueError(command)

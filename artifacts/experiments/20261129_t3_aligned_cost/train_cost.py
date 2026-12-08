"""Measure native T3's clean context cost on real, capped training updates."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


# Some of the historical experiment modules read numeric CLI arguments
# during import. Keep this runner's shape and mode private to the runner.
ARGS = sys.argv[1:] if __name__ == '__main__' else []
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HERE = Path(__file__).resolve().parent
CONTEXT = []
LAYERS = []
DTYPES = set()


def timed(fn, log, *args, **kwargs):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    output = fn(*args, **kwargs)
    b.record()
    log.append((a, b))
    return output


class TimedMemory(T3.Memory):
    release_training_context = True
    measure_layers = True

    def __init__(self, den, cfg):
        super().__init__(den, T3.PL.load()['code'].W, cfg['edm']['shortcut'])

    def layer(self, i, h, run):
        if not self.measure_layers:
            return super().layer(i, h, run)
        DTYPES.add(str(h.dtype))
        return timed(super().layer, LAYERS, i, h, run)


class CompactCarry(TimedMemory):
    direct_carry_copy = True

    def __init__(self, den, cfg):
        super().__init__(den, cfg)
        self.checked = False

    def empty(self, n):
        state = super().empty(n)
        state['pend_h'] = state['pend_h'].bfloat16()
        return state

    def layer(self, i, h, run):
        assert torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16
        if not self.checked:
            self.checked = True
            with torch.no_grad():
                tail = h[:, -self.window - T3.CTX_P:]
                # The carry is consumed only by the autocast linear value
                # projection, whose actual operand is already BF16.
                ref = self.banks[i].phi_v(tail)
                packed = self.banks[i].phi_v(tail.bfloat16().to(h.dtype))
                assert ref.dtype == torch.bfloat16 and torch.equal(ref, packed)
        value = super().layer(i, h, run)
        run['bank'][i]['pend_h'] = run['bank'][i]['pend_h'].bfloat16()
        return value


def install(model, cfg):
    return T3.install(model, cfg, memory_factory=TimedMemory)


def install_compact(model, cfg, memory_factory=CompactCarry):
    mem = T3.install(model, cfg, memory_factory=memory_factory)
    den = model.denoiser
    den.blocks[-1].__dict__['t3_end_clean'] = True
    native_head = den.head

    def head(h, c):
        if mem.run is not None and mem.run['mode'] == 'clean':
            return None
        return native_head(h, c)

    den.head = head
    return mem


def main(steps, mode):
    T3.OUT = HERE / 'train_runs'
    original = T3.context_pass
    T3.context_pass = lambda *a, **kw: timed(original, CONTEXT, *a, **kw)
    enabled = mode != 'off'
    label = f'{dict(off="base", on="t3", compact="compact")[mode]}_{steps}'
    n = 6
    values = T3.train(updates=n, steps=steps, saves=[], label=label, memory_on=enabled,
                      install_fn=install_compact if mode == 'compact' else install)
    def avg(rows):
        cut = len(rows) // n
        return sum(a.elapsed_time(b) for a, b in rows[cut:]) / 1000 / (n - 1)
    summary = {'steps': steps, 'memory_on': enabled, 'all_s': values, 'warm_mean_s': float(np.mean(values[1:])),
               'context_role_seconds': avg(CONTEXT), 'bank_layer_seconds': avg(LAYERS),
               'h_activation_dtypes': sorted(DTYPES), 'peak_gib': torch.cuda.max_memory_allocated() / 2**30}
    (HERE / f'{label}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main(int(ARGS[0]), ARGS[1])

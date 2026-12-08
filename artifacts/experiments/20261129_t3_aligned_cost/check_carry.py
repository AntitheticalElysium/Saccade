"""Exercise the compact clean-role carry on the same real input and noise."""

import json

import torch

from .train_cost import HERE, T3


class Complete(Exception):
    pass


def main():
    original_pass = T3.context_pass
    rows = []

    def paired(den, x0, action, memory, fix, uid, valid, pos, state, boot, gen, **kwargs):
        rng = gen.get_state()
        a = original_pass(den, x0, action, memory, fix, uid, valid, pos, state, boot, gen, **kwargs)
        end, head = den.blocks[-1], den.head
        end.__dict__['t3_end_clean'] = True
        den.head = lambda *_args: None
        gen.set_state(rng)
        try:
            packed = dict(state, pend_h=state['pend_h'].bfloat16())
            b = original_pass(den, x0, action, memory, fix, uid, valid, pos, packed, boot, gen, **kwargs)
        finally:
            den.head = head
            end.__dict__.pop('t3_end_clean')
            den.t3.run = a
        rec = {
            'reads_bit_equal': all(torch.equal(x[len(fix)], y[len(fix)]) for x, y in zip(a['reads'], b['reads'])),
            'writes_bit_equal': all(torch.equal(x['vals'], y['vals']) for x, y in zip(a['bank'], b['bank'])),
            'carry_bit_equal': all(torch.equal(a['new_state'][k], b['new_state'][k]) for k in a['new_state']),
            'nonzero_prefix': bool(state['pend_h'].any()),
        }
        assert all(rec[k] for k in ('reads_bit_equal', 'writes_bit_equal', 'carry_bit_equal')), rec
        rows.append(rec)
        if len(rows) == 6:
            assert any(r['nonzero_prefix'] for r in rows)
            raise Complete
        return a

    ckpt = T3.OUT / 'model_3000.pt'
    T3.OUT = HERE / 'carry_check_scratch'
    T3.context_pass = paired
    try:
        T3.evaluate(ckpt, 'temporary_carry_check')
    except Complete:
        (HERE / 'paired_carry_check.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(json.dumps(rows), flush=True)
    finally:
        T3.context_pass = original_pass


if __name__ == '__main__':
    main()

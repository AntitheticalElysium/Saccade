"""Validate the fast value-side solve inside the full training and DEV paths."""

import json
import sys

import numpy as np

ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
from .bank import value_float
from .run import HERE, Integrated, ReadParity, T3, train


class FastIntegrated(Integrated):
    whiten = staticmethod(value_float)


class FastReplay(T3.Memory):
    whiten = staticmethod(value_float)


def evaluate():
    weights = HERE/'run/integrated_64_128_host/model_128.pt'
    T3.OUT = HERE/'run/eval'
    def install(model,cfg):
        return T3.install(model,cfg,memory_factory=lambda den,c: FastReplay(den,T3.PL.load()['code'].W,c['edm']['shortcut']))
    T3.evaluate(weights,'value_fp32',read_probe=ReadParity(compare_live=False),install_fn=install,controls=('memory','empty'))
    with np.load(T3.OUT/'eval_integrated.npz') as base, np.load(T3.OUT/'eval_value_fp32.npz') as fast:
        for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new'):
            np.testing.assert_array_equal(base[k],fast[k])
        draws = np.random.default_rng(1130).integers(0,1<<30,size=(6000,len(np.unique(base['ep']))))
        fields = ['full','archived','archived_exact_pose','archived_unseen_pose','new','s0_full','s0_archived']
        result = {k:T3.paired(fast['compiled/'+k],base['compiled/'+k],base['ep'],draws) for k in fields}
        result['maximum_absolute_loss_row_delta'] = {k:float(np.max(np.abs(fast['compiled/'+k]-base['compiled/'+k]))) for k in fields}
    (HERE/'value_paired.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    if ARGS==['eval']:
        evaluate()
    else:
        train(int(ARGS[0]),4,'integrated_value_fp32',bank_class=FastIntegrated)

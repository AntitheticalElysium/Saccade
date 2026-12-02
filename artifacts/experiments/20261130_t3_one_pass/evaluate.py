"""Replay one-pass trained weights with the training and deployment writers."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]
N = importlib.import_module('artifacts.experiments.20261130_t3_writer_noise.replay')
T3 = N.T3
C = importlib.import_module('artifacts.experiments.20261129_t3_aligned_cost.replay')
HERE = Path(__file__).resolve().parent


class Aligned(C.Compare):
    modes = ('aligned',)

    def __init__(self):
        super().__init__('staged')
        self.modes = type(self).modes

    def __call__(self, mem, run, _archive, _labels, choices):
        with torch.autocast('cuda', enabled=False):
            route = C.cached_route(mem, run, choices, self.world_cells, self.null, self.local_reach, self.cache)
            return {'aligned': C.make_reads(mem, run, route, C.grouped_reads)}


def evaluate(source, noise):
    native = T3.OUT/'model_3000.pt'
    weights = native if source == 'start' else HERE/'run/ramp/model_160.pt'
    T3.OUT = HERE/'run/eval'
    if noise == 'noise':
        saved = torch.load(T3.ROOT/T3.CFG['start'], map_location='cpu', mmap=True, weights_only=False)
        T3.context_pass = N.NoisyContext('ramp', saved)
        del saved
        factory = N.install
    else:
        factory = T3.install
    T3.evaluate(weights, f'{source}_{noise}', install_fn=factory, read_probe=Aligned(), controls=('memory', 'empty'))


def compare():
    root = HERE/'run/eval'
    ref = Path(C.HERE)/'run/eval_aligned_staged.npz'
    outcomes = {}
    for noise, start in (('noise',root/'eval_start_noise.npz'),('clean',ref)):
        with np.load(start) as a, np.load(root/f'eval_end_{noise}.npz') as b:
            for k in ('ep','ts','count_archived','count_archived_exact_pose','count_archived_unseen_pose','count_new'):
                np.testing.assert_array_equal(a[k],b[k])
            ep = a['ep']
            draws = np.random.default_rng(301130).integers(1 << 30,size=(6000,len(np.unique(ep))))
            kinds = ('full','archived','archived_exact_pose','archived_unseen_pose','new','s0_archived_unseen_pose')
            native_arm = 'cached_align' if noise == 'clean' else 'aligned'
            pairs = {'end_vs_start_native': ('memory','memory',b,a),
                     'end_vs_start_aligned': ('aligned',native_arm,b,a),
                     'start_aligned_vs_start_empty': (native_arm,'empty',a,a),
                     'end_aligned_vs_end_empty': ('aligned','empty',b,b),
                     'end_empty_vs_start_empty': ('empty','empty',b,a)}
            outcomes[noise] = {name:{k:T3.paired(x[f'{left}/{k}'],y[f'{right}/{k}'],ep,draws) for k in kinds}
                               for name,(left,right,x,y) in pairs.items()}
    with np.load(ref) as pre_clean, np.load(root/'eval_start_noise.npz') as pre_noise, \
         np.load(root/'eval_end_clean.npz') as post_clean, np.load(root/'eval_end_noise.npz') as post_noise:
        for z in (pre_noise, post_clean, post_noise):
            np.testing.assert_array_equal(pre_clean['ep'],z['ep'])
            np.testing.assert_array_equal(pre_clean['ts'],z['ts'])
        outcomes['writer_gap'] = {}
        for kind in kinds:
            def ratio(z, key):
                return np.bincount(np.unique(ep,return_inverse=True)[1],z[f'{key}/{kind}'])
            pre, a, post, b = (ratio(z,key) for z,key in ((pre_noise,'aligned'),(pre_clean,'cached_align'),
                                                        (post_noise,'aligned'),(post_clean,'aligned')))
            samples = draws % len(a)
            read = lambda x: x[samples].sum(1)
            change = 100*((read(post)/read(b)) - (read(pre)/read(a)))
            outcomes['writer_gap'][kind] = {
                'start_noisy_vs_clean': round(float(100*(pre.sum()/a.sum()-1)),3),
                'end_noisy_vs_clean': round(float(100*(post.sum()/b.sum()-1)),3),
                'change_points_95': np.round(np.quantile(change,(0.025,0.975)),3).tolist()}
    (HERE/'paired.json').write_text(json.dumps(outcomes,indent=2)+'\n')
    print(json.dumps(outcomes),flush=True)


if __name__ == '__main__':
    if ARGS == ['compare']:
        compare()
    else:
        evaluate(*ARGS)

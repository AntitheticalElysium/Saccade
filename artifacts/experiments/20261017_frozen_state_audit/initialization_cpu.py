"""CPU-only exact predictor-initialization check for the frozen-state control.

No CUDA bundle, training, learned inference or active-directory writes. The J
construction follows the outer RNG: ModelBundle.create uses fork_rng and restores
the incoming outer state; the patch projector then advances it before predictor
construction. FD and Raw reset the same seed immediately before the predictor.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['EVAL_DEVICE'] = 'cpu'
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'artifacts/experiments/20261016_spatial_encoder'
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(SOURCE))

import torch
from d4mj.config import load_recipe
from d4mj.lewm import LeWMProjector
from spatial_encoder import PatchPredictor


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_sha(d):
    h = hashlib.sha256()
    for k,t in d.items():
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode()); h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    config = load_recipe(SOURCE.parents[2] / 'd4mj/recipes/lewm_mamba_raw.json')
    result = dict(schema='frozen_state_predictor_initialization_cpu_v1',
        torch_version=torch.__version__, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        protocol='For each seed: FD predictor after manual_seed(seed); J predictor after repeating the seed then constructing LeWMProjector(192,config.encoder); Raw after repeating seed immediately before predictor. ModelBundle.create is not instantiated; its fork_rng preserves the outer stream.',
        seeds={}, sources_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in (
            Path(__file__), SOURCE/'raw_predictor.py',SOURCE/'spatial_encoder.py',
            SOURCE/'FROZEN_STATE_CONTROL_PREREG.md',ROOT/'d4mj/world_api.py',
            ROOT/'d4mj/lewm.py', ROOT/'d4mj/recipes/lewm_mamba_raw.json')})
    for seed in (20260731,20260732):
        torch.manual_seed(seed)
        fd = PatchPredictor(4).state_dict()
        torch.manual_seed(seed)
        proj = LeWMProjector(192,config.encoder)
        joint = PatchPredictor(4).state_dict()
        torch.manual_seed(seed)
        raw = PatchPredictor(4).state_dict()
        assert fd.keys() == joint.keys() == raw.keys()
        rows = {}
        for k in fd:
            rows[k] = dict(shape=list(fd[k].shape),elements=fd[k].numel(),
                fd_sha256=tensor_sha(fd[k]),joint_sha256=tensor_sha(joint[k]),raw_sha256=tensor_sha(raw[k]),
                fd_equals_raw=bool(torch.equal(fd[k],raw[k])),
                fd_equals_joint=bool(torch.equal(fd[k],joint[k])),
                fd_joint_equal_elements=int((fd[k] == joint[k]).sum()),
                fd_joint_max_abs_difference=float((fd[k]-joint[k]).abs().max()))
        result['seeds'][str(seed)] = dict(
            predictor_tensors=len(rows),predictor_elements=sum(r['elements'] for r in rows.values()),
            fd_raw_equal_tensors=sum(r['fd_equals_raw'] for r in rows.values()),
            fd_joint_equal_tensors=sum(r['fd_equals_joint'] for r in rows.values()),
            fd_joint_equal_elements=sum(r['fd_joint_equal_elements'] for r in rows.values()),
            fd_joint_max_abs_difference=max(r['fd_joint_max_abs_difference'] for r in rows.values()),
            fd_state_sha256=state_sha(fd),raw_state_sha256=state_sha(raw),joint_state_sha256=state_sha(joint),
            patch_projector_rng_consumption_state_sha256=state_sha(proj.state_dict()),tensors=rows)
        assert result['seeds'][str(seed)]['fd_raw_equal_tensors'] == len(rows)
    out = ROOT / 'artifacts/eda/frozen_state_audit_v1'
    out.mkdir(parents=True,exist_ok=True)
    (out/'initialization_cpu.json').write_text(json.dumps(result,indent=1)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='tensors'} for k,v in result['seeds'].items()},indent=1))


if __name__ == '__main__':
    main()

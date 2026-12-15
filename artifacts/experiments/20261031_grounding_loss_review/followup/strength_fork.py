"""Diagnostic MSE-dose control; independent calibration bounds memory. Not a production recipe."""
import hashlib
import importlib
import json
import numpy as np
import torch
F=importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.forks')
original=F.losses
CALIB=json.loads((F.HERE/'SM/calibration.json').read_text())
CHECKED=False

def losses(model,chunk,carry,cache,targets,cfg,arm):
    global CHECKED
    terms,carry,cache=original(model,chunk,carry,cache,targets,cfg,'MM')
    if arm=='SM':
        if not CHECKED:
            h=hashlib.sha256()
            for k in sorted(chunk):h.update(k.encode());h.update(np.ascontiguousarray(chunk[k]).tobytes())
            assert h.hexdigest()==CALIB['first_batch_sha256']
            CHECKED=True
        terms['tsp']=terms['tsp']*CALIB['gain']
    return terms,carry,cache

if __name__=='__main__':
    torch.set_num_threads(4);F.losses=losses;F.run('SM',256)
    p=F.HERE/'SM/identity.json';d=json.loads(p.read_text())
    d.update(strength_control=CALIB,strength_wrapper_sha256=F.TR.file_sha256(__file__),first_batch_asserted=CHECKED)
    p.write_text(json.dumps(d,indent=2))

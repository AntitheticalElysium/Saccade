"""Independent-process repeat of the paired counter reader/sampler contract at MM."""
import importlib
import sys
import torch
R=importlib.import_module('artifacts.experiments.20261031_grounding_loss_review.followup.read_panel')

if __name__=='__main__':
    torch.set_num_threads(4)
    ck=torch.load(R.HERE/'MM/endpoint.pt',weights_only=False,map_location='cpu');cfg=ck['cfg']
    m=R.M.M0(cfg).to(R.DEV);m.load_state_dict(ck['model']);m.eval();del ck
    R.HERE=R.HERE/'repro';R.HERE.mkdir(exist_ok=True)
    R.counters(m,cfg,sys.argv[1],5);R.counters(m,cfg,sys.argv[1],0)

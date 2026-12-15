"""Real AP1 trainer with an isolated bank substitution and identical forks."""
import argparse
import json
import tempfile
import time
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from saccade import model as M, train as T, data as D, predictive_eye as PE
from .bank import install

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
HIST=HERE.parent/"20261208_ap1_handoff_speed/run/trained_memory"


def load(source):
    return torch.load(source,map_location="cpu",mmap=True,weights_only=False)


def run(mode,seed,short,long):
    torch.set_num_threads(2)
    root=OUT/f"train_{mode}_{seed}_{short}_{long}"
    root.mkdir(exist_ok=True)
    if (root/"done.json").exists():return
    cfg=T.load_cfg()
    input_path=HIST/"native/weights.pt"
    eye=load(HIST/"native/eye.pt"); eye.update(settings=cfg['fixation']['predictive_eye'],rung=4,published=eye['candidate'],served_version=eye['version'],trace_rows=0,log_bytes=0)
    eye.pop("rung",None);eye.pop("last_validation_frame",None)
    start=12500-short
    seed_src=load(HIST/"native/latest.pt")
    streams=D.Streams(D.load_split(cfg)['train'],16,8,seed,D.frame_offsets(D.load_split(cfg)['train']),sensor=cfg['memory']['sensor'])
    seed_src.update(model=load(input_path)['model'],world_seed=seed,cfg=cfg,streams=streams.state(),provenance=T.run_provenance(cfg),
                    fixation_controller=eye,state=dict(update=start,frames=start*1024,next_ckpt=1))
    assert not seed_src['opt']['state']
    torch.manual_seed(seed);seed_src['rng']=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    ctor=M.PlaceMemory.__init__
    def bank_init(mem,config):
        ctor(mem,config)
        if mode!='ridge':
            install(mem,mode)
    # The codebook must live on the same device as the model both before and after .to().
    eye_instances=[]
    class Eye(PE.Controller):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw);eye_instances.append(self)
        def prepare(self,chunk,streams,carry,belief,record,frames,update):
            rel=update-start
            if rel and rel%16==0:
                self.published.load_state_dict(self.candidate.state_dict());self.served_version=self.version
            return super().prepare(chunk,streams,carry,belief,record,frames,update)
    if mode!='ridge':
        short_mem=M.PlaceMemory(cfg);install(short_mem,mode)
        seed_src['place']=short_mem.empty(16,8,'cpu')
    with tempfile.TemporaryDirectory(prefix="ap1-bank-fork-") as temp:
        tmp=Path(temp);T.atomic_checkpoint(seed_src,tmp/'latest.pt')
        del seed_src,eye
        begin=time.perf_counter()
        with patch.object(M.PlaceMemory,'__init__',bank_init),patch.object(PE,'Controller',Eye):
            world=T.p1(cfg,seed,tmp,updates=start+short+long,checkpoints=False,log_every=1)
        torch.cuda.synchronize();elapsed=time.perf_counter()-begin
        rows=[json.loads(x) for x in (tmp/'log.jsonl').read_text().splitlines()]
        trace=np.fromfile(tmp/'predictive_gaze.bin',dtype=PE.TRACE)
        assert len(rows)==short+long and len(trace)==(short+4*long)*1024
        np.save(root/'fixations.npy',trace['window'])
        (root/'log.jsonl').write_text((tmp/'log.jsonl').read_text())
        T.atomic_checkpoint(world.state_dict(),root/'world.pt')
        T.atomic_checkpoint(eye_instances[-1].state(),root/'eye.pt')
        mean={n:float(np.mean([r['sec_per_update'] for r in rows if r['steps']==n][1:])) for n in (64,256) if sum(r['steps']==n for r in rows)>1}
        report=dict(mode=mode,seed=seed,updates=short+long,frames=len(trace),seconds=elapsed,steady_mean=mean,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,initial_world_sha=T.file_sha256(input_path))
        (root/'done.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('seed',type=int);p.add_argument('--short',type=int,default=96);p.add_argument('--long',type=int,default=16)
    run(**vars(p.parse_args()))

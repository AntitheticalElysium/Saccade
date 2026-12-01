"""Matched native and C self-fed dreams. Keep the sensory donor program and supplied motion fixed."""
import argparse
import inspect
from pathlib import Path

from . import audit
from . import cache_free as C
from .cache_free import W,FR,M


def run(arm,weights,label,reserve=4,frames=8,full_overlay=False):
    audit.install_loader(arm,weights)
    loader=W.load_world
    def load(update):
        model,cfg,parts=loader(update)
        W.RUN=C.OUT/label
        W.RUN.mkdir(exist_ok=True)
        return model,cfg,parts
    W.load_world=load
    src=inspect.getsource(W.LM.panel)
    ns=vars(W.LM).copy()
    exec(src.replace('[:8 if smoke else 120]', '[:16]').replace('6 if smoke else 40','12'),ns)
    W.LM.panel=ns['panel']
    make=(lambda mem:C.fetcher(mem,reserve,total=frames)) if arm=='c' else C.U.candidates
    FR.FrameMemory.fetch=lambda self,*args,**kwargs:make(self)(*args,**kwargs)
    if arm=='c':
        M.context_pass=lambda *args,**kwargs:None
    if full_overlay:
        original=W.DreamMemory.write_dream
        def write_dream(self,*args):
            index=int(self.n[0])
            original(self,*args)
            # Every dreamed percept is already stored. In this probe its entire
            # observation can compete, on the dream-local ledger only.
            self.wm[:,index]=C.PL.tables(self.p)['world']
        W.DreamMemory.write_dream=write_dream
    src=inspect.getsource(W.reading4)
    src=src.replace('smp = parts["motion"].sample(last_p[sl["memory"]], last_v[sl["memory"]], pa[sl["memory"]], gm)',
                    'smp = rec_m[None].expand(MF, -1)')
    src=src.replace('    eps_all = sorted({k[2] for k in acc})',
                    '    res["by_episode"] = [[*k,*v] for k,v in sorted(acc.items())]\n    eps_all = sorted({k[2] for k in acc})')
    # S2 runs the conditional glimpse path via M.sample. Per-frame physical projections retained by
    # that sampler are separate from any history and are discarded before the next step.
    exec(compile(src,W.__file__,'exec'),vars(W))
    W.reading4(2000,smoke=True,H=16,MF=2)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['c','native']);p.add_argument('label');p.add_argument('--weights',type=Path)
    p.add_argument('--reserve',type=int,choices=[0,2,4],default=4)
    p.add_argument('--frames',type=int,choices=[4,6,8],default=8)
    p.add_argument('--full-overlay',action='store_true')
    a=p.parse_args();run(a.arm,a.weights,a.label,a.reserve,a.frames,a.full_overlay)

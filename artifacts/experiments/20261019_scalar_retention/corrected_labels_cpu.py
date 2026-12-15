"""Native evaluation labels only; never imported by the continuation trainer."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
BASE=OUT;OUT=BASE/'corrected_followthrough'
def run():
    settings();d=load(BASE/'targets.pt');ys=[];roots=d['roots']
    for r in roots:
        q=load(BASE/f"native/{r['id']}.pt");rw=q['reward'].float();de=q['dead'].bool()
        primary=torch.stack((rw[...,0],rw.sum(-1),(~de[...,0]).float(),(~de[...,-1]).float()),-1)
        delta=(q['stats'][...,:4].float()-q['base'][:4]).flatten(-2)
        ys.append(torch.cat((primary,delta),-1))
    y=torch.stack(ys);assert y.shape==(712,17,2,12) and torch.isfinite(y).all()
    train={r['episode_id'] for r in roots if r['pool']=='train'};dev={r['episode_id'] for r in roots if r['pool']=='dev'};assert train.isdisjoint(dev)
    save(OUT/'evaluation/native_labels.pt',dict(roots=roots,y=y,names=['reward_h1','reward_h4','continue_h1','continue_h4']+
        [f'{v}_delta_h{h}' for h in (1,4) for v in ('health','food','drink','energy')],
        source_sha256=pins([Path(__file__),HERE/'CORRECTION_03.md',HERE/'FOLLOWTHROUGH_PROTOCOL.md',HERE/'FOLLOWTHROUGH_EVAL_DETAILS.md',BASE/'data_manifest.json'])))
    log(stage='native_labels_prepared',roots=len(roots),fit_roots=sum(r['split']=='fit' for r in roots),dev_episodes=len(dev),training_labels=False)
if __name__=='__main__':run()

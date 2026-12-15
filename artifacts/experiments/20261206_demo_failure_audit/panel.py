"""Seal the fresh v4 turn/straight panel and score any compatible world against it."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

HERE = Path(__file__).resolve().parent
PRODUCTION = HERE.parent/'20261206_pacman_production/run'
CORPUS = 'artifacts/pacman_support_v4'
FIRST = importlib.import_module('artifacts.experiments.20261206_v3_result_audit.first_step')
SHORT = importlib.import_module('artifacts.experiments.20261206_v3_result_audit.short_prefix')
SCORE = FIRST.SCORE
ARMS = ('turn','straight')


def lines(path):
    with path.open() as f:
        for line in f: yield json.loads(line)


def builds(split, episodes):
    tasks = {r['key']:r for r in lines(PRODUCTION/f'{split}_render.jsonl')}
    metadata = {r['key']:r for r in lines(PRODUCTION/f'{split}_episodes.jsonl') if r.get('root')}
    groups = {}
    for i,ep in enumerate(episodes):
        meta = metadata.get(ep.key)
        if meta is None: continue
        row = D.episode_fields(ep)
        root = row['matched_decision']
        assert root['split'] == split and root['target_frame'] == 48
        t = root['target_frame']
        def state(idx):
            for view in meta['views']:
                size = view['end'] - view['begin']
                if idx < size:
                    source = tasks[view['asset']]
                    j = view['begin']+idx-source['first']
                    head,x,y = source['pose'][j]
                    return [x+32,y,*[source[k][j] for k in ('score','lives','level','phase')],head]
                idx -= size
            raise IndexError(ep.key)
        trial = groups.setdefault(root['key'],dict(root=root['key'],strict=root['strict'],anchor=state(t-1),branches={}))
        assert trial['anchor']==state(t-1)
        if root['arm']=='turn': trial.update(frame=t,source_index=i,key=ep.key)
        trial['branches'][root['arm']] = dict(states=[state(t)],keys=[int(row['actions_taken'][t-1])],source_index=i)
    panel = dict(split=split,horizon=1,corpus=CORPUS,trials=list(groups.values()))
    assert len(panel['trials'])==(100 if split=='dev' else 120)
    for trial in panel['trials']:
        assert set(trial['branches'])==set(ARMS) and all(trial['branches'][k]['states'][0][-2]==0 for k in ARMS)
    _, factual = SCORE.starts_and_targets(panel,ARMS)
    assert SCORE.measure(panel,{k:v[:,:,:2] for k,v in factual.items()})['both_first_directions_correct']==len(groups)
    return panel


@torch.inference_mode()
def factual_floor(panel,model,episodes,reader):
    truths = {k:[] for k in ARMS}
    for j in range(0,len(panel['trials']),16):
        part=panel['trials'][j:j+16]
        for k in ARMS:
            images=np.stack([D.frames_of(episodes[r['branches'][k]['source_index']],r['frame'],r['frame'])[0] for r in part])
            encoded=model.perception.periphery(torch.from_numpy(images))[0]
            truths[k].append(reader.player.read(encoded)[0].numpy()[:,None])
    return SCORE.measure(panel,{k:np.concatenate(v) for k,v in truths.items()})


@torch.inference_mode()
def evaluate(panel,model,cfg,episodes,reader):
    targets = {k:[] for k in ARMS}
    for j in range(0,len(panel['trials']),8):
        part = panel['trials'][j:j+8]
        snaps = [SHORT.warm_short(model,cfg,episodes,r['source_index'],r['frame'],48) for r in part]
        for k in ARMS:
            actions = [r['branches'][k]['keys'][0] for r in part]
            if j==0 and k=='turn':FIRST.verify(model,cfg,snaps,actions)
            latent = [FIRST.coarse(model,cfg,snaps,actions,n+j,False) for n in (26641,26643)]
            targets[k].append(np.stack([reader.player.read(z)[0].numpy() for z in latent]))
    data = {k:np.concatenate(v,axis=1) for k,v in targets.items()}
    checks = [SCORE.measure(panel,{k:v[i,:,None] for k,v in data.items()}) for i in (0,1)]
    return checks,data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('dev','final'),default='dev')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--reader',type=Path)
    p.add_argument('--name',default='v2')
    p.add_argument('--factual-only',action='store_true',help='Verify the reader without generating trajectories')
    a=p.parse_args()
    torch.set_num_threads(2)
    options=json.loads((D.ROOT/CORPUS/'loader_options.json').read_text())
    eps=D.load_split(options)[a.split]
    panel=builds(a.split,eps)
    output=HERE/'run'
    (output/f'sealed_v4_{a.split}.json').write_text(json.dumps(panel,indent=2)+'\n')
    if a.checkpoint is None: return
    if a.reader is None:p.error('A checkpoint-specific reader is required')
    reader=StateReader(a.reader)
    model,cfg=load_world(a.checkpoint,torch.device('cpu'),reader.world_sha256)
    digest=T.file_sha256(a.checkpoint)
    target=output/f'{a.name}_{a.split}_panel_report.json'
    report={'world_sha256':digest,'panel_split':a.split}
    if a.factual_only:
        if target.exists():
            report=json.loads(target.read_text())
            assert report['world_sha256']==digest
    else:
        report['draws'], tracks=evaluate(panel,model,cfg,eps,reader)
        np.savez(output/f'{a.name}_{a.split}_tracks.npz',**tracks)
    report['factual_reader_floor']=factual_floor(panel,model,eps,reader)
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()

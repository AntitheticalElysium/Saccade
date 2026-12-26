"""CPU simulator. Two external checks on whether each diagnostic admits rewards."""
import os,sys,gc,ctypes,time,json
from pathlib import Path
import numpy as np
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='2',LP_NUM_THREADS='1',PYOPENGL_PLATFORM='egl')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'20261224_maze_motor'))
import sim as S
def trial(seed,who,play=None):
    z,eye=next(S.make([f'15:{seed}']))
    k=S.K.Every(z) if who=='teacher' else None
    r=np.random.default_rng([1226,seed])
    seen=[];score=0;first=1000
    missing=0
    for t in range(1000):
        cam,rot=z.pose()
        goal=z.goal
        seen.append(cam[:2].copy())
        if who=='teacher':
            rgb,_,seg=eye.look()
            row=k(t,cam,rot.reshape(3,3),S.K.fills(seg,z))
            cmd,taught,found=row[goal]
            assert z.goal==goal
            missing+=int(not taught)
        elif who=='random':
            cmd=int(r.integers(6))
        else:
            cmd=int(play['command'][t])
            assert np.array_equal(cam,play['xyz'][t]) and int(play['goal'][t])==goal
        paid,wall,touch=z.step(cmd)
        if play is not None:
            assert paid==play['reward'][t] and touch==play['touched'][t]
        if paid:first=min(first,t+1)
        score+=paid
    z.env.close()
    return dict(seed=seed,score=float(score),first=int(first),squares=len(np.unique(np.array(seen)//2,axis=0)),missing=missing)
if __name__=='__main__':
    log=D/'run'/'floors'
    log.mkdir(exist_ok=True)
    t0=time.time()
    for start in [38270001,37260001]:
        for offset in range(24):
            seed=start+offset
            p=log/f'{seed}.json'
            if p.exists():continue
            row={}
            # Replay the first pilot batch independently without the instructor.
            replay=['play'] if start==38270001 and offset<8 else []
            for who in replay+['teacher','random']:
                play=None
                if who=='play':
                    with np.load(D/'run'/'guided'/'uniform_0.npz')as z:
                        play={name:z[name][:,offset]for name in ['command','goal','xyz','reward','touched']}
                row[who]=trial(seed,who,play)
                gc.collect()
                ctypes.CDLL(None).malloc_trim(0)
            p.write_text(json.dumps(row))
            print(seed,round(time.time()-t0,2),flush=True)
    all_=[json.loads(p.read_text())for p in sorted(log.glob('*.json'))]
    assert len(all_)==48
    out={}
    for group,z in [('motors',all_[:24]),('guidance',all_[24:])]:
        out[group]={}
        for key in ['teacher','random']:
            v=[a[key]for a in z];scores=np.array([a['score']for a in v])
            y=scores[np.random.default_rng(72).integers(len(v),size=(10000,len(v)))].mean(1)
            out[group][key]=dict(mean=scores.mean(),range=np.quantile(y,[.025,.975]).tolist(),
                                 games_paid=int((scores>0).sum()),maps=v)
            print(group,key,scores.mean(),flush=True)
    out['replayed']=sum('play'in v for v in all_)
    (D/'navigation_reference.json').write_text(json.dumps(out,indent=1)+'\n')

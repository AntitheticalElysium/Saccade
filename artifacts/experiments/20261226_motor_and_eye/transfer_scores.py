"""Independent evidence and location controls for the learned fixation readouts. No new fits."""
from pathlib import Path
import numpy as np
from scipy.special import softmax,log_softmax
from compare_eyes import load,SOURCES,R
from eye_scores import merge,groups,emit,estimate

def study():
    q=load('test')
    saved=dict(np.load(R/'ranking.npz'))
    models={n:{k:saved[n+'_'+k] for k in ['right','swap','task','plan'] if n+'_'+k in saved}for n in SOURCES}
    for n in ['attention','all_with_task','flat']:models[n]=dict(np.load(R/('pop_'+n+'.npz')))
    cpu=merge()
    keys=lambda entries:{tuple(a[:3]):j for j,a in enumerate(entries)}
    gpu=[dict(np.load(p))for p in sorted((R/'pathways').glob('*.npz'))]
    bg={k:np.concatenate([a[k]for a in gpu]) for k in gpu[0]}
    scene=q['id'][:,[0,2,1]].astype(int)
    ids=scene[:,0]
    assert len(scene)==len(np.unique(scene,axis=0))==332
    def reorder(data,field):
        lookup=keys(data['id'])
        pick=[lookup[tuple(s)]for s in scene]
        assert np.all(q['requested']==data['id'][pick,3:5]) and np.all(q['actions']==data[field][pick])
        return {k:x[pick]for k,x in data.items()}
    cpu=reorder(cpu,'teach');bg=reorder(bg,'labels')
    assert np.array_equal(bg['location'],cpu['id'][:,5])
    sel=groups(cpu)
    target=q['actions'].astype(int)
    sharp=cpu['command'][:,[0,1],[0,1]]
    full=bg['raw'][:,:,5]
    real,cross1,cross2=np.split(full,3,axis=2)
    def score(z):
        return np.take_along_axis(log_softmax(z.astype(float),-1),target[:,:,None,None],-1)[...,0]
    def right(z):return (z.argmax(-1)==target[:,:,None]).astype(float)
    observed=q['score']
    match=(q['current']==target[:,:,None]).astype(float)
    factors=dict(action=observed,correct=match,
                 CPU=score(sharp[:,:,:49]),coarse=score(sharp[:,:,49:]),
                 changed_precision=score(real),swap_content=.5*(score(cross1)+score(cross2)),
                 swap_address=.5*(np.roll(score(cross1),24,2)+np.roll(score(cross2),-24,2)),
                 CPU_correct=right(sharp[:,:,:49]),
                 acuity=score(sharp[:,:,:49])-score(sharp[:,:,49:]))
    factors['image_effect']=factors['changed_precision']-factors['swap_content']
    factors['position_effect']=factors['changed_precision']-factors['swap_address']
    factors['outcome']=q['target'][...,0]
    factors['visual']=q['target'][...,1]
    y=np.stack(list(factors.values()),axis=-1)
    names=list(factors)+['paired']
    out={}
    for method in ['command','predictive','mixed']:
        def dist(z):
            physical=z.astype(float)[...,:2].sum(-1)
            act=z.astype(float)[...,2]
            w={'command':act,'predictive':physical,'mixed':(physical+.5*act)/1.25}[method]
            return softmax(w/.125,-1)
        def value(p):
            val=((p-1./49.)[...,None]*y[None]).sum(3).mean(2)
            both=(p*match[None]).sum(-1).prod(-1)-match.mean(-1).prod(-1)
            return np.concatenate([val,both[...,None]],-1)
        results=out[method]={}
        values={n:{k:value(dist(z))for k,z in states.items()}for n,states in models.items()}
        for tag,left in {n:v for n,v in sel.items()if n in ('redraw','visible','hidden_strict')}.items():
            report=results[tag]={}
            for name,x in values.items():
                rec=report[name]={}
                for k in ['right','swap','vs_task','vs_image','task','plan']:
                    if k in ['task','plan'] and k not in x:continue
                    sub=x['right'] if k=='right' else (x['right']-values[k[3:]]['right'] if k.startswith('vs_') else x['right']-x[k])
                    ns=names if k in ('right','swap','task','plan') else ['action','correct','paired','outcome','visual']
                    sample=sub[:,left,:].mean(0)[:,[names.index(n)for n in ns]]
                    rec[k]=dict(zip(ns,estimate(sample.T,ids[left])))
    emit('specificity',out)
    for arm in ['task','intention','task+intention','attention','all_with_task','flat']:
        x=out['command']['redraw'][arm]
        for k in ['right','swap','task','plan']:
            if k in x:print(arm,k,*[np.round(x[k][n],5) for n in ['action','CPU','coarse','correct']])
if __name__=='__main__':study()

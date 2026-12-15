"""Paired episode-bootstrap summaries of the predeclared frozen-world tests; CPU only."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N_BOOT = 2000


def interval(values, episodes):
    values, episodes = np.asarray(values,float), np.asarray(episodes)
    u, ix = np.unique(episodes, return_inverse=True)
    total, count = np.bincount(ix,weights=values), np.bincount(ix)
    r = np.random.default_rng(2031)
    take = r.integers(0,len(u),size=(N_BOOT,len(u)))
    b = total[take].sum(1)/count[take].sum(1)
    return {'mean':float(values.mean()),'ci95':np.quantile(b,[.025,.975]).tolist(),
            'contexts':len(values),'episodes':len(u)}


def main():
    Z = dict(np.load(HERE/'samples.npz'))
    rows = json.loads((HERE/'branches.json').read_text())['rows']
    ep = np.array([r['episode'] for r in rows])
    kind = np.array([r['kind'] for r in rows]); group = np.array([r['group'] for r in rows])
    start = np.array([r['start'] for r in rows])[Z['context']]
    metrics = {
        'verified_plus1': Z['read_known'] & (Z['read_value']==start+1),
        'verified_copy': Z['read_known'] & (Z['read_value']==start),
        'verified_truth': Z['read_known'] & (Z['read_value']==Z['truth_value']),
        'unknown': ~Z['read_known'],
        'plus1_upper_bound': (~Z['read_known']) | (Z['read_value']==start+1),
        'real_counter_correct': Z['real_read_value']==Z['truth_value'],
        'real_counter_known': Z['real_read_known'],
        'pixel_plus1': Z['pixel_value']==start+1,
        'gen_event_p':Z['gen_event_p'], 'real_event_p':Z['real_event_p'],
        'real_reward_nll':Z['real_true_reward_nll'],
        'gen_expected_reward':Z['gen_expected_reward'], 'truth_reward':Z['truth_reward'],
    }
    def collapse(mask, metric):
        idx=np.flatnonzero(mask)
        idx=idx[np.lexsort((Z['draw'][idx],Z['context'][idx]))]
        ids, inv=np.unique(Z['context'][idx],return_inverse=True)
        return ids,np.bincount(inv,weights=np.asarray(metrics[metric][idx],float))/np.bincount(inv)
    result={'groups':{},'paired':{},'checks':{}}
    result['checks']['samples']=len(Z['context'])
    result['checks']['contexts']=len(rows)
    result['checks']['real_counter_accuracy']=float(metrics['real_counter_correct'].mean())
    for world in ('base','p1f'):
        for hist in ('guided','random'):
            base=(Z['world']==world)&(Z['history']==hist)
            for k in ('wood','drink'):
                for gr in ('all','appearance','increment'):
                    pop=(kind[Z['context']]==k)&(True if gr=='all' else group[Z['context']]==gr)
                    for action in (5,0):
                        for fix in ('rule','cover','map'):
                            mask=base&pop&(Z['action']==action)&(Z['fixation']==fix)
                            if not mask.any():continue
                            key=f'{world}/{hist}/{k}/{gr}/{action}/{fix}'
                            d={}
                            for metric in metrics:
                                ids,v=collapse(mask,metric)
                                d[metric]=interval(v,ep[ids])
                            result['groups'][key]=d
                        for f0,f1 in [('rule','map'),('rule','cover')]:
                            key=f'{world}/{hist}/{k}/{gr}/{action}/{f0}-{f1}'
                            d={}
                            for metric in ('verified_plus1','gen_event_p','real_event_p','real_reward_nll'):
                                ia,a=collapse(base&pop&(Z['action']==action)&(Z['fixation']==f0),metric)
                                ib,b=collapse(base&pop&(Z['action']==action)&(Z['fixation']==f1),metric)
                                assert np.array_equal(ia,ib)
                                d[metric]=interval(a-b,ep[ia])
                            result['paired'][key]=d
    (HERE/'summary.json').write_text(json.dumps(result,indent=2))
    for world in ('base','p1f'):
        for hist in ('guided','random'):
            for k in ('wood','drink'):
                for action in (5,0):
                    print(world,hist,k,'DO' if action==5 else 'NOOP',flush=True)
                    for f in ('rule','cover','map'):
                        d=result['groups'][f'{world}/{hist}/{k}/all/{action}/{f}']
                        print(' ',f,{q:round(d[q]['mean'],4) for q in ('verified_plus1','unknown','verified_truth',
                              'gen_event_p','real_event_p','real_reward_nll','pixel_plus1')})
    print('CHECKS',result['checks'])


if __name__=='__main__':main()

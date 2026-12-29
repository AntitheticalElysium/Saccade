"""Verify that only the imitation target changes when the game ignores voluntary commands."""
import json
from unittest.mock import patch
from context import TR,D,HERE,np
from awake import exclusion,get
def main():
    cfg=TR.load_cfg()
    eps=D.load_split(cfg)['train']
    stats={}
    for seed in (1,3):
        args=(eps,8,8,seed,cfg['memory']['sensor'],cfg['data']['corpora'])
        a,b=(TR.WA.Lessons(*args)for _ in range(2))
        row=stats[seed]={'frames':0,'before':0,'masked':0,'after':0,'starts':0}
        for i in range(48):
            c=a.next(64)
            with patch.object(TR.WA,'exogenous',exclusion):
                d=b.next(64)
            for key,x in c.items():
                if key!='teach':np.testing.assert_array_equal(x,d[key])
            old,new=c['teach'][:,8:],d['teach'][:,8:]
            changed=old!=new
            assert np.all(new[changed]==17) and np.all(old[changed]<17)
            for lane,t in zip(*np.where(changed)):
                j=t+8
                episode=c['episode'][lane,j]
                visit=episode//D.LIVES
                life=episode%D.LIVES
                # The stream retains only active worlds and prefix history,
                # so references for older visits can already be gone.
                if visit in b.visits:
                    e=eps[b.visits[visit]['lives'][life]]
                    k=int(c['ts'][lane,j])
                    assert k<e.T and get(e)[1][k] and not get(e)[0][k]
            row['frames']+=int(old.size)
            row['before']+=int(np.count_nonzero(old<17))
            row['after']+=int(np.count_nonzero(new<17))
            row['masked']+=int(changed.sum())
            row['starts']+=int(c['first'][:,8:].sum())
        assert row['before']-row['masked']==row['after'] and row['masked']>0
    print(stats)
    (HERE/'sleep_tapes.json').write_text(json.dumps(stats,indent=1)+'\n')
if __name__=='__main__':main()

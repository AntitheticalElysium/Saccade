"""Read-only integrity closure: sample axes, common rows, unchanged real references and pinned source."""
import hashlib,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    output={'files':{},'real_sampler_reference_max_difference':0.,'source':{}}
    for folder,draws,expected in [('timeline',2,22),('solver',4,30),('controls',4,20),('readout',2,20),('initialization',4,4)]:
        files=sorted((HERE/folder).glob('*.npz'));assert len(files)==expected,(folder,len(files),expected)
        for p in files:
            z=np.load(p);classes=sorted({k.split('__')[0] for k in z.files});rows={}
            for cl in classes:
                a={k.split('__',1)[1]:z[k] for k in z.files if k.startswith(cl+'__')}
                n=len(a['episode']);assert n%draws==0
                for k,v in a.items():
                    assert len(v)==n,(p.name,cl,k,v.shape,n)
                    assert np.isfinite(v).all(),(p.name,cl,k,'nonfinite')
                    if k.startswith(('real_','gen_')) and any(k.endswith(q) for q in ('reward_pos','reward_neg','death_joint','death_oracle_reward','reward_true_p')):
                        assert v.min()>=-1e-6 and v.max()<=1+2e-6,(p.name,cl,k,v.min(),v.max())
                    if k in ('episode','t','reward','death','light') or (k.startswith('real_') and not k.endswith('features')):
                        u=v.reshape(n//draws,draws,*v.shape[1:])
                        assert np.array_equal(u,np.broadcast_to(u[:,0:1],u.shape)),(p.name,cl,k,'not repeated')
                rows[cl]=n//draws
            output['files'][str(p.relative_to(HERE))]=rows
    for w in ('p1f','beta','original'):
        for gaze in ('random','guided'):
            b=np.load(HERE/f'solver/{w}_{gaze}_e3c1.npz')
            for p in (HERE/'solver').glob(f'{w}_{gaze}_*.npz'):
                z=np.load(p)
                for k in b.files:
                    if k.endswith(('__episode','__t','__reward','__death')):assert np.array_equal(b[k],z[k]),(p,k)
                    if '__real_' in k:
                        d=float(np.max(abs(b[k]-z[k])));assert d<1e-6,(p,k,d)
                        output['real_sampler_reference_max_difference']=max(d,output['real_sampler_reference_max_difference'])
    for folder in ('field','first_step'):
        for p in (HERE/folder).glob('*.npz'):
            z=np.load(p)
            for k in z.files:assert np.isfinite(z[k]).all(),(p,k)
    pins=json.loads((HERE/'source_manifest.json').read_text())['source_sha256']
    for p,h in pins.items():
        v=hashlib.sha256((ROOT/p).read_bytes()).hexdigest();assert v==h,p;output['source'][p]=v
    output['passed']=True
    (HERE/'integrity.json').write_text(json.dumps(output,indent=1)+'\n')
    print('PASS',len(output['files']),'prediction files; matched sample axes, finite outputs, identical real sampler references and source pins',flush=True)


if __name__=='__main__':main()

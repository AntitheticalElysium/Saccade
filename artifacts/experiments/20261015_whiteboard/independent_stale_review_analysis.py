"""Independent CPU summaries; contract saved before reviewing root diagnostic outputs."""
import json, hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
D=ROOT/'artifacts/eda/whiteboard'
INP=D/'independent_stale_oracle_cpu_inputs.pt'
ROWS=D/'independent_stale_oracle_cpu_rows.json'
CONTRACT=D/'independent_stale_review_contract.json'
OUT=D/'independent_stale_review_summary.json'
ARMS=('fresh','original','player_fixed','semantic_fixed','pixel_identical','semantic_recontext')
B=2000

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(v):return None if len(v)==0 else float(np.mean(v))
def auc(sc,lab):
    sc=np.asarray(sc);lab=np.asarray(lab,dtype=bool)
    if not lab.any() or lab.all():return None
    o=np.argsort(sc,kind='stable'); ss=sc[o]; rank=np.empty(len(sc));a=0
    while a<len(sc):
        b=a+1
        while b<len(sc) and ss[b]==ss[a]:b+=1
        rank[o[a:b]]=(a+b-1)/2+1;a=b
    return float((rank[lab].sum()-lab.sum()*(lab.sum()+1)/2)/(lab.sum()*(~lab).sum()))
def value(r,metric):
    if metric=='toward_zombie':return float(sum(r['toward'])),len(r['toward'])
    if metric=='toward_window':return (mean(r['toward']),1) if r['toward'] else (0.,0)
    if metric=='edit_cell':return float(sum(r['edit_errors'])),len(r['edit_errors'])
    if metric=='edit_window':return (mean(r['edit_errors']),1) if r['edit_errors'] else (0.,0)
    if metric=='scroll':return float(r['scroll_correct']),1
    raise KeyError(metric)
def comparison(pairs,metric,ia,ib):
    ep=sorted(set(a['episode'] for a,b in pairs));emap={e:i for i,e in enumerate(ep)}
    sums=np.zeros((len(ep),2),dtype=np.float64)
    for a,b in pairs:
        av,aw=value(a,metric);bv,bw=value(b,metric);assert aw==bw
        sums[emap[a['episode']]]+=(av-bv,aw)
    keep=sums[:,1]>0;sums=sums[keep];n=len(sums)
    if not n:return {'difference':None,'CI95':None,'episodes':0,'weight':0}
    rng=np.random.default_rng(2026101507)
    pick=rng.integers(0,n,size=(B,n));agg=sums[pick].sum(1);bs=agg[:,0]/agg[:,1]
    return {'difference':float(sums[:,0].sum()/sums[:,1].sum()),'CI95':np.quantile(bs,[.025,.975]).tolist(),'episodes':n,'weight':int(sums[:,1].sum())}
def main():
    contract=json.loads(CONTRACT.read_text());assert contract['registered_before_reading_outputs']
    cache=torch.load(INP,map_location='cpu',weights_only=False);state=json.loads(ROWS.read_text());records=cache['records'];rr=state['rows'];n=len(records)
    assert state['source_sha256']==cache['source_sha256']
    indexed={(r['seed'],r['index'],r['arm']):r for r in rr};assert len(indexed)==len(rr)
    expected={(s,i,a) for s in (1,2) for i in range(n) for a in ARMS};assert set(indexed)==expected,(len(indexed),len(expected))
    res={'contract_sha256':sha(CONTRACT),'input_sha256':sha(INP),'rows_sha256':sha(ROWS),'preparation':cache['preparation'],'windows':n,'episode_clusters':len(set(p['episode'] for p in records)),'seeds':{},'provenance':{}}
    for arm in ARMS[1:-1]:
        fields=records[0]['content_checks'][arm];tot={k:sum(p['content_checks'][arm][k] for p in records) for k in fields}
        tot['aged_map_share']=tot['aged_map_cells_span']/tot['map_cells_span'];tot['aged_cross_position_map_share']=tot['aged_cross_position_cells_span']/tot['map_cells_span'];tot['copied_map_share']=tot['copied_map_cells_span']/tot['map_cells_span'];res['provenance'][arm]=tot
    for seed in (1,2):
        sub={}
        for subset in ('next_scroll_zero','all'):
            ids=[i for i in range(n) if subset=='all' or indexed[seed,i,'fresh']['next_scroll']==0]
            stats={};comparisons={}
            for arm in ARMS:
                rows=[indexed[seed,i,arm] for i in ids];met={}
                for name in ('toward_zombie','toward_window','edit_cell','edit_window','scroll'):
                    v=[value(r,name) for r in rows];sv=sum(a for a,b in v);sw=sum(b for a,b in v);met[name]={'mean':sv/sw if sw else None,'weight':sw,'episode_clusters':len(set(r['episode'] for r in rows if value(r,name)[1]))}
                met['health']={'positives':sum(r['health_drop'] for r in rows),'windows':len(rows),'auc':auc([r['health_score'] for r in rows],[r['health_drop'] for r in rows])}
                stats[arm]=met
            comp=[(a,'fresh') for a in ARMS[1:]]+[(a,'original') for a in ARMS[2:]]+[('semantic_recontext','semantic_fixed')]
            for a,b in comp:
                comparisons[a+'-'+b]={name:comparison([(indexed[seed,i,a],indexed[seed,i,b]) for i in ids],name,a,b) for name in ('toward_zombie','toward_window','edit_cell','edit_window','scroll')}
            sub[subset]={'windows':len(ids),'episodes':len(set(indexed[seed,i,'fresh']['episode'] for i in ids)),'arms':stats,'comparisons':comparisons}
        res['seeds'][str(seed)]=sub
    OUT.write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps({'summary':str(OUT),'windows':n,'episode_clusters':res['episode_clusters']}))
    for s,d in res['seeds'].items():
        for subset,ss in d.items():
            print('seed',s,subset,'windows',ss['windows'],'episodes',ss['episodes'])
            for arm in ARMS:
                v=ss['arms'][arm];print(arm,'toward',v['toward_zombie'],'edits',v['edit_cell'],'scroll',v['scroll'],'health',v['health'])
            for a,b in [('original','fresh'),('semantic_fixed','fresh'),('pixel_identical','fresh'),('semantic_recontext','semantic_fixed')]:
                print(a+'-'+b,'toward',ss['comparisons'][a+'-'+b]['toward_zombie'],'edit',ss['comparisons'][a+'-'+b]['edit_cell'])
if __name__=='__main__':main()

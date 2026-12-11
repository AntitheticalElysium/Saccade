"""Summarize the paired tests directly from their saved measurements."""
import json
from pathlib import Path
import numpy as np
from .train_arm import HERE,OUT

def read(p):return json.loads(p.read_text())
def interval(v):
    return f"{v['delta']:+.2f}% [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
def md_table(headers,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers),*rows])+'\n'
def summaries():
    g=read(OUT/'paired.json');c=read(OUT/'contrasts.json');dream=read(OUT/'dreams.json')
    methods=['ridge','orthogonal','mub_min','balanced_min']
    result={}
    for panel,mask in [('replicate','archive'),('load','archive'),('ordinary','archive'),('changes','changed'),('replicate_drift','archive'),('replicate','all'),('ordinary','all')]:
        rows=[]
        for mode in methods[1:]:
            for seed in (73034,94673):
                key=f'{mode}_{seed}_{panel}'
                if key not in g: continue
                v=g[key][mask]
                rows.append([mode,seed,v['cells'],interval(v['rgb']),interval(v['ref']),interval(v['rgb_empty'])])
        result[f'{panel}_{mask}']=md_table(['Writer','Seed','Scored cells','Pixel error vs ridge','Common latent error vs ridge','Pixel error vs own empty'],rows)
    contrast=[]
    for k,group in c.items():
        if k.endswith('_replicate'):
            contrast.append([k,interval(group['archive']['rgb'])])
    result['contrasts']=md_table(['Comparison on the high-load monitor','Archived pixel error'],contrast)
    timings=[]
    for mode in methods:
        for seed in (73034,94673):
            f=OUT/f'train_{mode}_{seed}_96_16/done.json'
            if f.exists():
                r=read(f)
                timings.append([mode,seed,r['frames'],f"{r['steady_mean']['64']:.3f}",f"{r['steady_mean']['256']:.3f}",f"{r['peak_gib']:.3f}"])
    result['timings']=md_table(['Writer','Seed','Observed frames','Seconds at 64','Seconds at 256','Peak GiB'],timings)
    rows=[]
    for mode,v in dream.items():
        for arm in ('fixed','own'):
            row=v[arm];early=v['paths_ending_early']
            rows.append([mode,arm,interval(row['rgb']['early']),interval(row['rgb']['late']),interval(row['rgb']['full']),
                        interval(row['ref']['full']),f"{early['candidate']}/{early['ridge']}" if arm=='own' else ''])
    result['dreams']=md_table(['Writer and seed','Control','Pixels, steps 1–8','Pixels, steps 17–32','Pixels, all 32','Latents, all 32','Paths with premature terminal, candidate/ridge'],rows)
    grounded=[]
    for mode in methods[1:]:
        for seed in (73034,94673):
            for pan in ('ordinary','replicate'):
                a=OUT/f'eval/{mode}_{seed}_{pan}.json';b=OUT/f'eval/ridge_{seed}_{pan}.json'
                if not a.exists() or not b.exists():continue
                x=read(a)['grounded'];y=read(b)['grounded']
                assert [(r['group'],r['chunk']) for r in x]==[(r['group'],r['chunk']) for r in y]
                keys=[k for k in x[0] if k not in ('group','chunk')]
                grounded.append([mode,seed,pan,len(x),*[f"{100*(sum(r[k] for r in x)/sum(r[k] for r in y)-1):+.2f}%" for k in keys]])
    result['grounded']=md_table(['Writer','Seed','Panel','Observed minibatches',*keys],grounded)
    return result

def main():
    s=summaries()
    text='# Detailed comparisons\n\nPixel and common latent percentages are ratios of sums at two matched noise levels, weighted 0.10 and 0.55. Negative values mean less error. Intervals resample whole episodes together. Lower predicted error than the same world with an empty bank shows the value of usable evidence on that panel.\n'
    titles={'replicate_archive':'Selected high-load monitor episodes','load_archive':'Independent high-load DEV cohort','ordinary_archive':'Ordinary DEV revisits','changes_changed':'Previously witnessed terrain changes on DEV','replicate_drift_archive':'Missing motion on high-load monitor episodes','replicate_all':'All map cells on the high-load panel','ordinary_all':'All map cells on ordinary episodes','contrasts':'Geometry, allocation and reader crossovers','timings':'Matched AP1 continuation costs','dreams':'Self-fed 32-step visual prediction','grounded':'Factual downstream heads on scored minibatches'}
    for k,v in s.items():text+='\n## '+titles[k]+'\n\n'+v
    text+='\nDreams use recorded motion and commands in both conditions. Fixed uses matched fixation and actual outcome inputs. Own samples fixation, reward and continuation. A terminal signal is fed back while all 32 visual steps continue for comparability. Factual head results weight each scored minibatch equally and are descriptive.\n'
    (HERE/'BENCHMARKS.md').write_text(text)
if __name__=='__main__':main()

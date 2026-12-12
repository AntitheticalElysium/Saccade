"""Detailed numerical tables, generated only from measured receipts."""
import json
from .crossed import OUT,HERE
def interval(d):
    return f"{d['pct']:+.1f}% [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]"

def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in (header,['---']*len(header),*rows))+'\n'

def main():
    d=json.loads((OUT/'paired.json').read_text())
    report=['# Frozen-world measurements','Rows refer to physical archived cells on the 16 high-load games, except for the separately labelled 32-game camera test. The primary pixel comparison scores 341 target cell occurrences with shared images, fixations and diffusion draws. Subgroup counts are given separately. Intervals resample episodes. The two training seeds share a starting world.']
    grid=[];rest=[]
    for m in ['ridge','mub_min']:
        for s in [73034,94673]:
            key=lambda r,t:f'verified-{m}-{m}-{s}-{r}-{t}'
            if not all(key(r,t) in d['raw'] for r,t in [(0,0),(0,1),(1,0),(1,1)]):continue
            grid.append([m,s,*[f"{d['raw'][key(r,t)]['mse']:.5f}" for r,t in [(0,0),(0,1),(1,0),(1,1)]]])
            rest.append([m,s,interval(d['paired'][f'{m} on {m} {s} geometry 01 vs 11']),interval(d['paired'][f'{m} on {m} {s} geometry 10 vs 11'])])
    report+=['## Correcting the lookup or the write address',table(['Writer','Training seed','Both clean','Clean donor, corrupt binding','Corrupt donor, clean binding','Both corrupt'],grid),
             table(['Writer','Training seed','Restore donor selection alone, vs both corrupt','Restore binding alone, vs both corrupt'],rest)]
    report+=['## Swapping the bank on the same slow model',table(['Fixed slow weights','Training seed','Compact vs ridge, clean','Compact vs ridge, corrupt'],
          [[m,s,*[interval(d['paired'][f'MUB vs ridge on {m} {s} {h}']) for h in ['00','11']]] for s in (73034,94673) for m in ['ridge','mub_min'] if f'MUB vs ridge on {m} {s} 11' in d['paired']])]
    if d['strength']:
        rr=[]
        for name,rows in sorted(d['strength'].items()):
            for cat in ('archive','donor_right','donor_wrong','wrong_different'):
                if cat not in rows:continue
                z=rows[cat]
                rr.append([name.removeprefix('dose-'),cat,z['cells'],f"{z['injected_energy']:.2f}",*[f"{z['doses'][k]['mse']:.5f}" for k in ('empty','quarter','half','intact')]])
        report+=['## Read-dose intervention',table(['Bank, slow weights, seed and input condition','Cells','Count','Mean squared injected feature norm','Empty','Quarter','Half','Intact'],rr)]
    if d['repair']:
        report+=['## Causal repair on the actual pixel test',table(['Writer, seed and recovery policy','Pixel MSE','vs silent dropout','vs clean motion'],[
            [k.removeprefix('repair-'),f"{r['mse']:.5f}",interval(r['vs_geometry']['11']),interval(r['vs_geometry']['00'])] for k,r in sorted(d['repair'].items())])]
    rr=[]
    for name in sorted(k for k in d if k.startswith('dream_camera')):
        for condition in ['real','supplied','held_pose']:
            for reader in ['token','terrain','both_confident']:
                z=d[name][f'{condition}_all_{reader}']
                rr.append([name.removeprefix('dream_camera_'),condition,reader,f"{z['kept']}/{z['total']}",*[f'{z[k][0]}/{z[k][1]}' for k in ('correct','moved','blocked')]])
    report+=['## Frame-to-frame visual camera registration', 'All matches in this table are to recorded motion, including the deliberate held-pose intervention. The separate camera-stats receipt also compares to the actual supplied constant pose in that intervention.',table(['Writer/seed','Condition','Readout','Scored','Matches recorded motion','Moved correctly','Stayed on blocked commands'],rr)]
    (HERE/'BENCHMARKS.md').write_text('\n\n'.join(report).rstrip()+'\n')
if __name__=='__main__':main()

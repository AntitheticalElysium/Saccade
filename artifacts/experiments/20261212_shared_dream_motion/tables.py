"""Format completed comparisons for the experiment notebook."""
import json
from .common import HERE,OUT

def md(header,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in (header,['---']*len(header),*rows))
def entry(v,unit=''):
    if v is None:return '—'
    return f"{v['delta']:+.2f}{unit} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"

def main():
    selected=json.load(open(OUT/'selected.json'))['candidate']
    screens=json.load(open(OUT/'screen_summary.json'))
    paragraphs=['# Shared-motion measurements','## Sensor and counterfactual controls']
    rows=[]
    for k in screens['pooled']:
        r=screens['pooled'][k]
        def pct(key):return f"{100*r[key][0]/r[key][1]:.1f}%"
        rows.append([k,*[pct(a+'_'+b) for a in ('factual','alternate','cue_only','bank_only') for b in ('move','stay')],f"{r['factual_mse']:.5f}"])
    paragraphs.append(md(['Scene input','Factual move','Factual stay','Forced move','Forced stay','Cue alone move','Cue alone stay','Address alone move','Address alone stay','Factual RGB MSE'],rows))
    paragraphs.append('The two readers must agree confidently and match the requested displacement. Every request stays in the denominator. There are 96 moves and 96 stays per arm and checkpoint, drawn from 48 held-out episodes. Cue alone and address alone are scored against the alternative displacement. Contradictory inputs test causal use and may be physically impossible in the real game.')
    results=json.load(open(OUT/'paired.json'));writer=[];scene=[];empty=[];tapes=[];safeguards=[];did=[];ancillary=[]
    for f,out in sorted(results.items()):
        _,seed,panel,cand,other,*rem=f.split('_');slow='_'.join(rem[1:]) if rem else 'own'
        for policy in ('sample','native_sample','record','engine'):
            prefix=policy+'/all/';comparison=prefix+'mub_min_'+cand+'-vs-ridge_'+cand
            if comparison not in out:continue
            v=out[comparison];q=v['known_terrain'];rr=out[policy+'/tape']
            writer.append([seed,panel,slow,policy,q['count'] if q else 0,entry(q),entry(v['camera']),entry(v['pixel'],'%'),entry(v['archive_pixel'],'%')])
            tapes.append([seed,panel,slow,policy,rr['steps'],rr['root_draws'],f"{rr['poses_match_at_32']:.3f}",f"{rr['full_path_matches']:.3f}",rr['terminal_samples'],str(rr['physical_load'])])
            inter=out[policy+'/all/interaction']
            did.append([seed,panel,slow,policy,entry(inter['known_terrain']),entry(inter['camera']),entry(inter['pixel'],'%')])
            for comparison in ('ridge_'+cand+'-vs-ridge_rigid','ridge_'+cand+'-vs-ridge_stationary','ridge_'+cand+'-vs-ridge_global','ridge_'+cand+'-vs-ridge_centered','ridge_'+cand+'-vs-ridge_innovation','ridge_'+cand+'-vs-ridge_visual'):
                if prefix+comparison not in out:continue
                v=out[prefix+comparison]
                ancillary.append([seed,panel,slow,policy,comparison,entry(v['camera']),entry(v['known_terrain']),entry(v['pixel'],'%'),entry(v['entity_pixel'],'%'),entry(v['fine_rgb'],'%')])
            for w in ('ridge','mub_min'):
                at=out[prefix+w+'_'+cand+'-vs-'+w+'_'+other]
                scene.append([seed,panel,slow,policy,w,entry(at['camera']),entry(at['confident_correct']),entry(at['known_terrain']),entry(at['pixel'],'%')])
                if policy in ('record','engine'):
                    safeguards.append([seed,panel,slow,policy,w,entry(at['novel_pixel'],'%'),entry(at['entity_pixel'],'%'),entry(at['vanished_rgb'],'%'),entry(at['appeared_rgb'],'%'),entry(at['fine_rgb'],'%'),entry(at['changed_correct']),entry(at['reward_nll'],'%')])
                key=prefix+w+'_'+cand+'-vs-'+w+'_cleared'
                if key in out:empty.append([seed,panel,policy,w,entry(out[key]['known_terrain']),entry(out[key]['pixel'],'%')])
    paragraphs+=['## Compact minus ridge',md(['Seed','Cohort','Slow weights','Motion tape','Archived cells','Known terrain (pp)','Camera (pp)','Same-pose RGB','Same-pose archived RGB'],writer),
                 '## Direct scene signal against native',md(['Seed','Cohort','Slow weights','Motion tape','Writer','Camera (pp)','Confident success (pp)','Known terrain (pp)','Same-pose RGB'],scene),
                 '## Change in the compact-minus-ridge difference from adding the scene signal',md(['Seed','Cohort','Slow weights','Motion tape','Archived terrain interaction (pp)','Camera interaction (pp)','RGB interaction / native ridge'],did),
                 '## Controlled scene-route comparisons',md(['Seed','Cohort','Slow weights','Tape','Comparison','Camera (pp)','Archived terrain (pp)','RGB','Mob-cell RGB','Fine RGB'],ancillary),
                 '## Inherited place store against cleared store',md(['Seed','Cohort','Motion tape','Writer','Known terrain (pp)','Same-pose RGB'],empty),
                 '## Change and outcome guards',md(['Seed','Cohort','Slow weights','Motion tape','Writer','New-to-prefix RGB','Mob-cell RGB','Vacated mob cell RGB','Newly occupied RGB','Fine-glimpse RGB','Changed terrain (pp)','Reward NLL'],safeguards),
                 '## Tapes and denominators',md(['Seed','Cohort','Slow weights','Motion tape','Steps','Draws with valid endpoint','Recorded pose match at 32','Recorded path match through 32','Sampled terminal signals','Distinct prefix poses'],tapes)]
    (HERE/'BENCHMARKS.md').write_text('\n\n'.join(paragraphs).rstrip()+'\n')
if __name__=='__main__':main()

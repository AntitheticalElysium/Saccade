"""Secondary post hoc audit of completed Part-B SAVED VECTORS only.

No model, corpus, simulator, fitting, parameter update or neural-network call.
Requires all eight registered checkpoints complete before reading vector values.
Raw and saved-preconditioned directions are sensitivities, not AdamW updates or
causal effects. This never replaces the registered primary gate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/eda/backbone_mechanism_v2'
STEPS=(1000,2000,4000,10000)
TERMS=('cls_pred','cls_sigreg','patch_mse_input','patch_mse_target','router_ce','patch_sigreg')
METRICS=('A1','A3','probe','A1_mob','A3_full_nonplayer')
GROUPS=('patch_pos_cls_embeddings','blocks_1-4','blocks_5-8','blocks_9-12','final_norm')
TOLERANCE=1e-5


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def which_group(name):
    match=re.search(r'(?:encoder\.layer|layers|layer)\.(\d+)\.',name)
    if match:
        layer=int(match.group(1))
        if not 0<=layer<12:raise ValueError('unexpected ViT block index')
        return 'blocks_1-4' if layer<4 else ('blocks_5-8' if layer<8 else 'blocks_9-12')
    if name.startswith('embeddings.'):return 'patch_pos_cls_embeddings'
    if name.startswith('layernorm.'):return 'final_norm'
    raise ValueError('unclassified true-ViT parameter '+name)


def make_slices(metadata):
    groups={name:[] for name in GROUPS};counts={name:0 for name in GROUPS}
    cursor=0
    for name,shape in metadata:
        if 'projector' in name:raise ValueError('CLS/projector parameter in ViT vector')
        size=math.prod(shape);group=which_group(name)
        groups[group].append((cursor,cursor+size));counts[group]+=size;cursor+=size
    if any(not v for v in groups.values()):raise ValueError('missing declared ViT parameter group')
    if sum(counts.values())!=cursor:raise ValueError('parameter groups are not a partition')
    return groups,counts,cursor


def signed(value,threshold):
    return 'harmful' if value>threshold else ('helpful' if value < -threshold else 'unresolved')


def available_stat(values,kind='mean'):
    values=[value for value in values if value is not None]
    return (statistics.mean(values) if kind=='mean' else statistics.median(values)) if values else None


def directional(metric_gradient,direction,slices):
    """Every group contribution is an additive parameter-coordinate dot product."""
    effect=-float(torch.dot(metric_gradient,direction))
    scale=float(metric_gradient.norm())*float(direction.norm())
    threshold=TOLERANCE*scale
    groups={name:-sum(float(torch.dot(metric_gradient[lo:hi],direction[lo:hi])) for lo,hi in blocks)
            for name,blocks in slices.items()}
    addition_error=abs(sum(groups.values())-effect)
    if addition_error/max(scale,1e-30)>1e-12:raise AssertionError('group effect sum failed')
    absolute=sum(abs(v) for v in groups.values())
    return dict(effect=effect,norm_product=scale,numerical_sign_tolerance=threshold,
                resolved_sign=signed(effect,threshold),normalized_directional_effect=effect/max(scale,1e-30),
                additive_group_effects=groups,
                group_effect_over_sum_absolute_group_effect={name:v/absolute if absolute else None for name,v in groups.items()},
                cross_group_cancellation_ratio=abs(effect)/absolute if absolute else None,
                group_sum_absolute_error=addition_error,
                note='Positive raises this local metric under descent; normalized group effects are signed dot products, not causal shares.')


def checkpoint(seed,step):
    tag=f's{seed}_{step}'
    vp=OUT/(tag+'_vectors.pt');jp=OUT/(tag+'.json')
    vector=torch.load(vp,map_location='cpu',mmap=True,weights_only=False)
    primary=json.loads(jp.read_text())
    if vector['checkpoint_sha256']!=primary['checkpoint_sha256']:raise AssertionError('checkpoint identity mismatch')
    metadata=vector['parameter_names_shapes']
    if [name for name,_ in metadata]!=primary['parameter_names']:raise AssertionError('parameter order mismatch')
    groups,counts,total=make_slices(metadata)
    if total!=primary['parameter_count']:raise AssertionError('parameter count mismatch')
    if set(vector['raw'])!=set(TERMS) or set(vector['metric_gradients'])!=set(METRICS):
        raise AssertionError('missing or extra registered term/metric vectors')
    pre=vector['preconditioner'].float()
    if pre.numel()!=total or not bool(torch.isfinite(pre).all() & (pre>0).all()):
        raise AssertionError('invalid saved preconditioner')
    raw={name:vector['raw'][name].float().double() for name in TERMS}
    # Match production's FP32 coordinate multiplication before its FP64 dot.
    conditioned={name:(vector['raw'][name].float()*pre).double() for name in TERMS}
    if any(v.numel()!=total or not bool(torch.isfinite(v).all()) for v in (*raw.values(),*conditioned.values())):
        raise AssertionError('invalid raw/preconditioned vector size or values')
    result=dict(seed=seed,step=step,parameter_count=total,parameter_group_counts=counts,
                checkpoint_sha256=primary['checkpoint_sha256'],metric_effects={},primary_reconstruction={},sign_comparisons=[])
    for metric in METRICS:
        gm=vector['metric_gradients'][metric].float().double()
        if gm.numel()!=total or not bool(torch.isfinite(gm).all()):raise AssertionError('invalid metric gradient')
        rows={mode:{term:directional(gm,gradients[term],groups) for term in TERMS}
              for mode,gradients in (('raw',raw),('saved_second_moment_preconditioned',conditioned))}
        for mode,terms in rows.items():
            effect=sum(row['effect'] for row in terms.values())
            groups_total={group:sum(row['additive_group_effects'][group] for row in terms.values()) for group in GROUPS}
            absolute=sum(abs(row['effect']) for row in terms.values())
            rows[mode]=dict(terms=terms,total_effect=effect,
                            additive_group_effects_of_total_direction=groups_total,
                            cross_term_cancellation_ratio=abs(effect)/absolute if absolute else None)
        result['metric_effects'][metric]=rows
        reference=primary['first_order_effects'][metric]
        errors={}
        for term in TERMS:
            rawrow=rows['raw']['terms'][term]
            prow=rows['saved_second_moment_preconditioned']['terms'][term]
            diff=abs(prow['effect']-reference['effect_per_term'][term])
            scaled=diff/max(prow['norm_product'],1e-30)
            if scaled>TOLERANCE:raise AssertionError((tag,metric,term,'primary mean reconstruction',scaled))
            threshold_diff=abs(prow['numerical_sign_tolerance']-reference['numerical_sign_tolerance'][term])
            if threshold_diff/max(prow['numerical_sign_tolerance'],1e-30)>2e-6:
                raise AssertionError('primary numerical threshold mismatch')
            errors[term]=dict(absolute_effect_difference=diff,norm_scaled_effect_difference=scaled,
                              primary_mean_of_FP32_per_cohort_products=reference['effect_per_term'][term],
                              reconstructed_product_of_saved_FP32_mean=prow['effect'],
                              allowance='FP32 averaging/multiplication do not commute exactly; compare against the declared norm-product guard')
            a,b=rawrow['resolved_sign'],prow['resolved_sign']
            label=(f'{a}_to_{b}' if a!=b and 'unresolved' not in (a,b)
                   else ('same_resolved_sign' if a==b and a!='unresolved' else 'involves_unresolved'))
            result['sign_comparisons'].append(dict(metric=metric,term=term,raw=a,preconditioned=b,
                                                    comparison=label,raw_normalized_effect=rawrow['normalized_directional_effect'],
                                                    preconditioned_normalized_effect=prow['normalized_directional_effect']))
        result['primary_reconstruction'][metric]=errors
    result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in (vp,jp)}
    return result


def summarize(checkpoints):
    flips=[dict(checkpoint=tag,**row) for tag,result in checkpoints.items() for row in result['sign_comparisons']
           if row['comparison'] in ('helpful_to_harmful','harmful_to_helpful')]
    counts={metric:{term:{label:sum(row['comparison']==label for result in checkpoints.values()
                                  for row in result['sign_comparisons'] if row['metric']==metric and row['term']==term)
                         for label in ('helpful_to_harmful','harmful_to_helpful','same_resolved_sign','involves_unresolved')}
                   for term in TERMS} for metric in METRICS}
    group_summary={}
    for metric in METRICS:
        group_summary[metric]={}
        for mode in ('raw','saved_second_moment_preconditioned'):
            group_summary[metric][mode]={}
            for term in TERMS:
                rows=[r['metric_effects'][metric][mode]['terms'][term] for r in checkpoints.values()]
                group_summary[metric][mode][term]=dict(
                    checkpoint_count=len(rows),
                    resolved_harmful_count=sum(r['resolved_sign']=='harmful' for r in rows),
                    resolved_helpful_count=sum(r['resolved_sign']=='helpful' for r in rows),
                    median_normalized_directional_effect=statistics.median(r['normalized_directional_effect'] for r in rows),
                    mean_signed_group_effect_over_sum_absolute_group_effect={group:available_stat(
                        r['group_effect_over_sum_absolute_group_effect'][group] for r in rows
                        if r['group_effect_over_sum_absolute_group_effect'][group] is not None) for group in GROUPS},
                    median_cross_group_cancellation_ratio=available_stat(
                        (r['cross_group_cancellation_ratio'] for r in rows),'median'))
    return dict(resolved_sign_flip_cases=flips,sign_comparison_counts=counts,group_effect_summary=group_summary,
                group_summary_normalization='For each checkpoint and term, each group dot divided by sum absolute group dots; then unweighted mean across eight checkpoints. Not a norm share or causal percentage.')


def markdown(result):
    summary=result['summary']
    lines=['# Saved-vector sensitivity review — secondary, post hoc','',
           'This reads completed Part-B average gradients, metric gradients and saved diagonal preconditioners. No model was called. It does not replace the registered primary reading, reconstruct AdamW updates or identify the cause of downstream D performance.','',
           f"The eight-checkpoint primary-effect reconstruction passed: maximum norm-scaled difference {result['maximum_primary_reconstruction_norm_scaled_error']:.3g}, against the unchanged 1e-5 guard. FP32 averaging and coordinate multiplication can differ slightly from averaging per-cohort effects.",'',
           'Positive effects locally worsen A1/A3 or fixed-reader MSE; negative effects locally improve them. Raw versus saved-preconditioned magnitudes have different scales, so the tables compare resolved signs and normalized directions.','',
           '## Resolved sign changes caused by changing the diagnostic metric in parameter space','',
           '| Metric | Term | Raw helpful → preconditioned harmful | Raw harmful → preconditioned helpful | Same resolved sign | Involves unresolved |',
           '|---|---|---:|---:|---:|---:|']
    for metric in METRICS:
        for term in TERMS:
            r=summary['sign_comparison_counts'][metric][term]
            lines.append(f"| {metric} | {term} | {r['helpful_to_harmful']} | {r['harmful_to_helpful']} | {r['same_resolved_sign']} | {r['involves_unresolved']} |")
    lines+=['','## Where the directional effects arise','',
            'Every row averages the signed additive group contribution divided by the sum of absolute group contributions within each checkpoint. Cancellation can make the entries sum near zero. These are metric-gradient dot products, not the groups with the largest gradient norms. Exact per-checkpoint effects and all sign-change cases are in `vector_review.json`.','',
            '| Metric | Direction | Term | Harmful / 8 | Median normalized effect | Embeddings | Blocks 1–4 | Blocks 5–8 | Blocks 9–12 | Final norm |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for metric in METRICS:
        for mode in ('raw','saved_second_moment_preconditioned'):
            for term in TERMS:
                r=summary['group_effect_summary'][metric][mode][term]
                vals=r['mean_signed_group_effect_over_sum_absolute_group_effect']
                label='raw' if mode=='raw' else 'saved preconditioned'
                cells=' | '.join(f'{100*vals[g]:+.1f}%' if vals[g] is not None else 'unavailable' for g in GROUPS)
                lines.append(f"| {metric} | {label} | {term} | {r['resolved_harmful_count']} | {r['median_normalized_directional_effect']:+.4f} | {cells} |")
    lines+=['','The raw/preconditioned comparison is a secondary sensitivity declared after the primary run began. The five metrics include two separately named sensitivities; they cannot substitute for legacy A1/A3. Four-cohort averages cannot recover per-cohort raw effects from these saved files. No uncertainty interval over encoder training or the historical trajectory is supplied.','']
    return '\n'.join(lines)


def main():
    progress=json.loads((OUT/'grad.json').read_text())
    expected={f'mop_s{s}@{k}' for s in (1,2) for k in STEPS}
    if not progress.get('complete') or set(progress.get('checkpoints',{}))!=expected:
        raise RuntimeError('All eight registered results must be complete before this secondary review is run')
    for seed in (1,2):
        for step in STEPS:
            if not (OUT/f's{seed}_{step}_vectors.pt').exists():raise RuntimeError('saved vectors incomplete')
    results={f's{seed}_{step}':checkpoint(seed,step) for seed in (1,2) for step in STEPS}
    maximum=max(v['norm_scaled_effect_difference'] for result in results.values()
                for errors in result['primary_reconstruction'].values() for v in errors.values())
    result=dict(analysis='secondary post hoc saved-vector sensitivity; primary gate unchanged',
                CPU_only=True,threads=torch.get_num_threads(),no_neural_network_passes=True,
                execution_guard='eight completed registered checkpoints and all eight vector artifacts',
                declared_norm_scaled_reconstruction_guard=TOLERANCE,
                maximum_primary_reconstruction_norm_scaled_error=maximum,
                groups=list(GROUPS),terms=list(TERMS),metrics=list(METRICS),checkpoints=results,summary=summarize(results),
                limits=['Raw and saved-second-moment-preconditioned directions are alternative local sensitivities, not historical AdamW updates.',
                        'Changing signs under diagonal preconditioning does not identify a causal training mechanism.',
                        'Group effects add over disjoint parameter coordinates; the largest gradient norm need not have the largest metric effect.',
                        'Saved vectors contain four-cohort means, so no additional per-cohort claims can be made from this review.',
                        'Optional A1_mob/A3_full_nonplayer sensitivities remain secondary and cannot replace the primary legacy metric gate.'],
                source_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__),str((OUT/'grad.json').relative_to(ROOT)):sha(OUT/'grad.json')})
    write(OUT/'vector_review.json',result)
    (HERE/'VECTOR_REVIEW.md').write_text(markdown(result))
    print(json.dumps(dict(output=str(OUT/'vector_review.json'),markdown=str(HERE/'VECTOR_REVIEW.md'),
                          checkpoints=len(results),sign_flips=len(result['summary']['resolved_sign_flip_cases']),
                          maximum_primary_reconstruction_norm_scaled_error=maximum),indent=2))


if __name__=='__main__':main()

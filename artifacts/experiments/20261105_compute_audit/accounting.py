"""Historical training/generation accounting and actual-QKV layout check. CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
import ast
import json
from pathlib import Path
import re
import statistics
import subprocess
import torch
from saccade import model as M,train as TR

HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    report={}
    old=subprocess.check_output(['git','show','204063f8:d4mj/config.py'],text=True)
    fields={}
    for node in ast.walk(ast.parse(old)):
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name):
            try:fields[node.target.id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    cfg={k:fields[k] for k in ['batch','sequence','sequence_long','long_only_fraction','long_batch_every','n_latents','packing']}
    assert cfg==dict(batch=4,sequence=16,sequence_long=64,long_only_fraction=.25,long_batch_every=4,n_latents=32,packing=2)
    N=20000
    long=sum(i>=N*(1-cfg['long_only_fraction']) or (i+1)%cfg['long_batch_every']==0 for i in range(N))
    frames=cfg['batch']*((N-long)*cfg['sequence']+long*cfg['sequence_long'])
    start={};times={}
    for line in (TR.ROOT/'artifacts/stage_a/run.log').read_text().splitlines():
        m=re.match(r'\[\s*(\d+)s\] (.*)',line)
        if not m:continue
        t,msg=int(m[1]),m[2]
        if msg.startswith('=== '):start[msg[4:-4]]=t
        if ': phase 1B done' in msg:
            name=msg.split(':')[0];times[name]=t-start[name]
    ref=json.loads((TR.ROOT/'artifacts/stage_a_olddesign/report_20k_preterminalfix.json').read_text())
    report['Direct_Flow']={'historical_config_commit':'204063f8','config':cfg,'updates_per_arm':N,
        'long_updates':long,'cached_frame_positions_per_arm':frames,'spatial_latents_per_frame':cfg['n_latents']//cfg['packing'],
        'note':'Frozen cached encoder; 20k mixed-length training loop includes optimizer/checkpoints. Generation is batch ONE and excludes encoder. Cost forward/backward diagnostic excludes optimizer and transfer.',
        'arms':{name:{'phase1B_seconds':t,'seconds_per_optimizer_update':t/N,'cached_positions_per_second':frames/t,
                       'generation_frames_per_second_B1':ref[name]['cost']['steps_per_second'],
                       'generation_backbone_passes':ref[name]['cost']['backbone_passes_per_step'],
                       'diagnostic_forward_backward_per_second':ref[name]['cost']['forward_backward_per_second']}
                for name,t in times.items()}}
    # These are actual project() output strides, not conveniently contiguous QKV.
    a=M.Attention(256,4)
    h=torch.randn(2,7,12,256);angles=torch.randn(2,7,12,32)
    qkv=a.project(h,angles)
    layouts=[]
    for name,x in zip(('q','k','v'),qkv):
        B,N,H,T,D=x.shape
        old=x.reshape(B*N,H,T,D);new=x.reshape(B,N*H,T,D)
        layouts.append({'tensor':name,'stride':list(x.stride()),
                        'old_reshape_is_view':old.untyped_storage().data_ptr()==x.untyped_storage().data_ptr(),
                        'new_reshape_is_view':new.untyped_storage().data_ptr()==x.untyped_storage().data_ptr()})
    assert layouts[-1]['old_reshape_is_view'] and not layouts[-1]['new_reshape_is_view']
    sizes=[]
    for B,T in [(16,72),(4,264)]:
        sizes.append({'B':B,'T':T,'removed_mask_copy_bytes':B*95*T*T,
                      'added_v_copy_bytes_bfloat16':B*95*4*T*64*2})
    report['mask_candidate_layout_audit']={'actual_project_output':layouts,'production_shape_bytes':sizes,
        'verdict':'Numerically equivalent but NOT recommended as a memory optimization: the naive grouping introduces a larger V copy. Needs a layout-aware GPU win before adoption.'}
    logs={
        'P1':'artifacts/saccade_m0/p1_world1/log.jsonl',
        'P1_F':'artifacts/experiments/20261030_p1_guided/run/log.jsonl',
        'F1_5':'artifacts/experiments/20261101_p1f15/run/log.jsonl',
        'F1_6':'artifacts/experiments/20261102_p1f16/run/log.jsonl',
        'F2':'artifacts/experiments/20261103_p1f2/run/log.jsonl',
    }
    report['saccade_logged_training']={}
    for name,path in logs.items():
        rows=[json.loads(line) for line in (TR.ROOT/path).read_text().splitlines()]
        phases={}
        for steps in (64,256):
            selected=[r['sec_per_update'] for r in rows if r.get('steps')==steps and r['update']>100]
            seconds=statistics.median(selected)
            phases[steps]={'median_seconds_per_optimizer_update':seconds,'logged_intervals':len(selected),
                           'counted_frames_per_update':16*steps,'counted_frames_per_second':16*steps/seconds}
        report['saccade_logged_training'][name]={'source':path,'phases':phases}
    cost=json.loads((HERE.parent/'20261101_factorised_denoiser/checks.json').read_text())['cost']
    report['factorisation_matched_GPU_optimizer_benchmark']={
        str(n):{'joint_seconds':cost[f'joint_update_{n}']['sec_per_update'],
                'factorised_seconds':cost[f'factorised_update_{n}']['sec_per_update'],
                'time_increase_fraction':cost[f'factorised_update_{n}']['sec_per_update']/cost[f'joint_update_{n}']['sec_per_update']-1}
        for n in (64,256)}
    report['source_sha256']={str(p.relative_to(TR.ROOT)):TR.file_sha256(p) for p in [TR.ROOT/'artifacts/stage_a/run.log',TR.ROOT/'artifacts/stage_a_olddesign/report_20k_preterminalfix.json',TR.ROOT/'saccade/model.py']}
    (HERE/'ACCOUNTING.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=1))


if __name__=='__main__':main()

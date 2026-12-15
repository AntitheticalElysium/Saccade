"""Separate head-only study; serial jobs, fixed stages, fail closed on errors."""
from common import *
import subprocess,datetime
def run(script,*args):
    tag='_'.join([script.removesuffix('.py'),*map(str,args)]).replace('--','')
    command=[str(ROOT/'.venv/bin/python'),str(HERE/script),*map(str,args)]
    print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),command=command)),flush=True)
    with (HERE/f'{tag}.log').open('a') as f:subprocess.run(command,cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'})
def main():
    assert json.loads((MEM/'finished.json').read_text())['native_and_belief_measurements_complete']
    assert json.loads((HERE/'math.json').read_text())['complete']
    run('mechanics_gpu.py')
    for seed in (1,2):run('features_gpu.py','--seed',seed)
    for stage in (1000,4000,10000):
        for seed in (1,2):
            for arm in ('mean','edm'):
                run('train_gpu.py','--seed',seed,'--arm',arm,'--stop-after',stage);run('audit_gpu.py','--seed',seed,'--arm',arm,'--update',stage)
    for seed in (1,2):run('evaluate_gpu.py','--seed',seed)
    run('score_cpu.py');z=json.loads((OUT/'scores.json').read_text());assert z['complete']
    write(OUT/'schedule.json',dict(complete=True,training_complete=True,H1_evaluation_complete=True,recursion_gate=z['recursion_authorized_by_registered_gate'],
        source_sha256=pins([Path(__file__),HERE/'mechanics_gpu.py',HERE/'features_gpu.py',HERE/'train_gpu.py',HERE/'audit_gpu.py',HERE/'evaluate_gpu.py',HERE/'score_cpu.py'])))
    # If the gate passes, a further registered H16 evaluation is necessary; this marker does not declare the research complete.
    print(json.dumps(dict(stage='generation_H1_study_complete',recursion_gate=z['recursion_authorized_by_registered_gate'])),flush=True)
if __name__=='__main__':main()

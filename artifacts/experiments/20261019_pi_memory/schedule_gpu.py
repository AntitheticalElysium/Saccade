"""Bounded serial schedule; stop on any failed check, no interference with other jobs."""
from common import *
import subprocess,datetime
def run(script,*args):
    tag='_'.join([script.removesuffix('.py'),*map(str,args)]).replace('--','')
    log=HERE/f'{tag}.log';command=[str(ROOT/'.venv/bin/python'),str(HERE/script),*map(str,args)]
    print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),command=command,log=str(log))),flush=True)
    with log.open('a') as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'})
def main():
    # Only already verified data/checks permit the campaign. No DEV-driven tuning.
    assert json.loads((HERE/'mechanics.json').read_text())['complete'] and load(OUT/'evaluation/tokens.pt')['complete']
    for stage in (500,1500,3000):
        for seed in (1,2):
            for arm in ('short15','long63'):
                run('train_gpu.py','--seed',seed,'--arm',arm,'--stop-after',stage)
                run('audit_gpu.py','--seed',seed,'--arm',arm,'--update',stage)
    for seed in (1,2):
        run('evaluate_gpu.py','--seed',seed,'--arm','parent','--update',0)
        for arm in ('short15','long63'):run('evaluate_gpu.py','--seed',seed,'--arm',arm,'--update',3000)
    write(OUT/'schedule.json',dict(complete=True,training_complete=True,native_evaluation_complete=True,
        source_sha256=pins([Path(__file__),HERE/'audit_gpu.py',HERE/'evaluate_gpu.py',HERE/'train_gpu.py',HERE/'mechanics.json'])))
if __name__=='__main__':main()

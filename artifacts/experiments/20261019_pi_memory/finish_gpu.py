"""Complete registered belief localization after the serial native memory schedule."""
from common import *
import subprocess
def run(script,*args):
    tag='_'.join([script.removesuffix('.py'),*map(str,args)]).replace('--','')
    with (HERE/f'{tag}.log').open('a') as f:
        subprocess.run([str(ROOT/'.venv/bin/python'),str(HERE/script),*map(str,args)],cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT,
            env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'})
def main():
    assert json.loads((OUT/'schedule.json').read_text())['complete']
    for seed in (1,2):
        for arm in ('parent','short15','long63'):run('belief_features_gpu.py','--seed',seed,'--arm',arm)
    run('score_cpu.py');run('belief_fit_cpu.py')
    write(OUT/'finished.json',dict(native_and_belief_measurements_complete=True,
        source_sha256=pins([Path(__file__),HERE/'belief_features_gpu.py',HERE/'score_cpu.py',HERE/'belief_fit_cpu.py',OUT/'scores.json',OUT/'belief_scores.json'])))
if __name__=='__main__':main()

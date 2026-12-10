"""Immediate detached continuation, waiting for this study's memory queue only."""
from common import *
import subprocess,time,datetime

def stamp(**z):print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),**z)),flush=True)
def check_contract():
    c=json.loads((HERE/'QUEUE_CONTRACT.json').read_text())
    for p,h in c['source_sha256'].items():assert sha(ROOT/p)==h,(p,'queued source drift')
def conflicts():
    z=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    busy=[]
    for item in z.stdout.splitlines():
        try:
            pid=int(item.strip());cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        except (ValueError,FileNotFoundError,PermissionError):continue
        if any(t in cmd for t in ('python','torchrun','train_')):busy.append(dict(pid=pid,command=cmd[:300]))
    return busy
def execute(path):
    check_contract();busy=conflicts()
    if busy:stamp(stage='waiting_for_external_GPU_process',processes=busy)
    while busy:time.sleep(60);busy=conflicts()
    stamp(stage='starting',path=str(path))
    logfile=path.with_suffix('.pipeline.log')
    with logfile.open('a') as f:subprocess.run([str(ROOT/'.venv/bin/python'),str(path)],cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT,
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'})
def main():
    check_contract();stamp(stage='waiting_for_memory_schedule')
    while not (MEM/'schedule.json').exists():
        z=subprocess.run(['systemctl','--user','show','codex-pi-memory-20261019.service','--property=ActiveState','--value'],capture_output=True,text=True)
        if z.stdout.strip() not in ('active','activating'):raise RuntimeError('Memory service ended without a completed schedule; stop for inspection.')
        time.sleep(60)
    assert json.loads((MEM/'schedule.json').read_text())['complete'];execute(ROOT/'artifacts/experiments/20261019_pi_memory/finish_gpu.py')
    execute(HERE/'schedule_gpu.py');stamp(stage='fixed_studies_completed')
    write(OUT/'pipeline.json',dict(complete=True,memory_native_and_belief_complete=True,stochastic_H1_complete=True,
        recursive_generation_evaluation_pending_if_gate_passes=json.loads((OUT/'scores.json').read_text())['recursion_authorized_by_registered_gate'],
        source_sha256=pins([Path(__file__),HERE/'QUEUE_CONTRACT.json'])))
if __name__=='__main__':main()

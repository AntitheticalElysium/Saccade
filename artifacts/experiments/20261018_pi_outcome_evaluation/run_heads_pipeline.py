"""Sequential encoder controls then diagnostic heads; never two GPU jobs."""
import os,subprocess,sys,time
from common import HERE,ROOT,OUT,write,sha

def run():
    state=dict(stages=[],world_training=False,actor_training=False)
    for script,log in [('encode_reward_gpu.py','encode.log'),('fit_gpu.py','fit.log')]:
        row=dict(script=script,script_sha256=sha(HERE/script),started_unix=time.time(),complete=False)
        state['stages'].append(row);write(OUT/'head_pipeline_status.json',state)
        print(f'Starting {script}',flush=True)
        with (HERE/log).open('w') as stream:
            result=subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,env=os.environ.copy(),stdout=stream,stderr=subprocess.STDOUT)
        row.update(finished_unix=time.time(),returncode=result.returncode,complete=result.returncode==0)
        write(OUT/'head_pipeline_status.json',state)
        if result.returncode:raise SystemExit(result.returncode)
        print(f'Completed {script}',flush=True)
    state['complete']=True;write(OUT/'head_pipeline_status.json',state)

if __name__=='__main__':run()

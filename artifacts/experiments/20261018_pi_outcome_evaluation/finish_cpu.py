"""Bounded completion of this assay after its existing GPU inference finishes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='4'
import json,subprocess,sys,time
from common import *

def run():
    start=time.monotonic();last=None
    while not (OUT/'evaluation_complete.json').exists():
        assert time.monotonic()-start<3*3600,'inference did not finish within the bounded three-hour wait'
        tail=(HERE/'evaluate.log').read_text().splitlines()[-1]
        if tail!=last:
            print(json.dumps(dict(stage='waiting_for_existing_inference',latest=tail)),flush=True);last=tail
        time.sleep(10)
    assert json.loads((OUT/'evaluation_complete.json').read_text())['complete']
    for script in ('analyse_cpu.py','integrity_cpu.py','make_figure_cpu.py'):
        print(json.dumps(dict(stage='CPU_postprocess',script=script)),flush=True)
        subprocess.run([sys.executable,'-u',str(HERE/script)],check=True,cwd=ROOT)
    assert json.loads((OUT/'scores.json').read_text())['complete']
    assert json.loads((OUT/'integrity.json').read_text())['complete']
    result=dict(complete=True,seconds_including_wait=time.monotonic()-start,
        no_training=True,CPU_only=True,source_sha256=pins([HERE/'finish_cpu.py',HERE/'analyse_cpu.py',
            HERE/'integrity_cpu.py',HERE/'make_figure_cpu.py',OUT/'scores.json',OUT/'integrity.json',OUT/'figure_sources.json']))
    write(OUT/'postprocessing_complete.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':run()

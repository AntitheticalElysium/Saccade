"""Wait for the verified final v3 save, then fit and score its eye on CPU once."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from saccade import train as T
from .optim import E, HERE


OUT=HERE/"run"/"final"
WORLD=E.ROOT/"20261206_ap1_pacman_v3"/"run"/"world"
FINAL=WORLD/"ckpt_10.pt"
MODULE="artifacts.experiments.20261206_pacman_eye_cpu"
PANELS="artifacts.experiments.20261206_saccade_cpu_cost.panels"


def update(stage, **kw):
    report={"stage":stage,"time_unix":time.time(),**kw}
    temporary=OUT/"progress.tmp"
    temporary.write_text(json.dumps(report,indent=2)+"\n")
    temporary.replace(OUT/"progress.json")
    print(json.dumps(report),flush=True)


def verified():
    if not FINAL.is_file():
        return None
    for row in reversed((WORLD/"log.jsonl").read_text().splitlines()):
        try:
            entry=json.loads(row)
        except json.JSONDecodeError:
            continue
        if entry.get("checkpoint")==10 and "monitor" in entry:
            ck=torch.load(FINAL,map_location="cpu",weights_only=False,mmap=True)
            if ck["state"]["frames"] != entry["frames"] or ck["state"]["frames"] < ck["cfg"]["p1"]["frames"]:
                raise ValueError("Final v3 checkpoint disagrees with the completed trainer log")
            return ck["state"]["frames"],T.file_sha256(FINAL)
    return None


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        update("waiting_for_final_v3",checkpoint=str(FINAL))
        while (ready:=verified()) is None:
            if time.time()-(WORLD/"log.jsonl").stat().st_mtime>2700:
                raise SystemExit("The v3 trainer log has been idle for 45 minutes without a completed final monitor")
            time.sleep(45)
        frames,digest=ready
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1",
             "SACCADE_PACMAN_EYE_OUT":str(OUT)}
        def run(name,module,*args):
            update(name,frames=frames,world_sha256=digest)
            with (OUT/f"{name}.log").open("ab") as log:
                subprocess.run([sys.executable,"-u","-m",module,*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        checkpoint=("--checkpoint",str(FINAL))
        try:
            run("wiring",MODULE+".check",*checkpoint)
            run("train_labels",MODULE+".measure","train","--count","176","--batch","3","--reuse-labels",*checkpoint)
            run("train_extra_labels",MODULE+".measure","train","--count","336","--skip","176","--name","train_extra","--batch","3","--reuse-labels",*checkpoint)
            run("cal_labels",MODULE+".measure","cal","--count","44","--visual","16","--batch","3","--reuse-labels",*checkpoint)
            run("dev_labels",MODULE+".measure","dev","--count","64","--visual","49","--batch","3","--reuse-labels",*checkpoint)
            run("fit",MODULE+".fit_and_read")
            run("steering",PANELS,*checkpoint,"--head",str(OUT/"local_refit.pt"),"--out",str(OUT),"--panel","steering","--batch","10")
            run("events",PANELS,*checkpoint,"--head",str(OUT/"local_refit.pt"),"--out",str(OUT),"--panel","events","--batch","10")
            update("complete",frames=frames,world_sha256=digest)
        except Exception as error:
            update("failed",error=str(error),world_sha256=digest)
            raise


if __name__=="__main__":
    main()

"""Run the bounded audit cases sequentially; hard timeout on each subprocess."""
import json
import subprocess
import sys
from pathlib import Path

P=Path(__file__).resolve().parent
cases=[("canonical","canonical_verified"),("unguided","unguided"),("guided","guided"),
       ("guided-short","guided-short"),("resumed-short","resumed-short"),("accept-random","accept-random")]
out={}
suffix=sys.argv[1] if len(sys.argv)>1 else ""
for mode,tag in cases:
    if suffix:tag=f"{tag}_{suffix}"
    with (P/f"gpu_{tag}.log").open("w") as log:
        p=subprocess.run([sys.executable,"-m","artifacts.experiments.20261030_p1_guided_review.check_gpu",mode,tag],
                         stdout=log,stderr=subprocess.STDOUT,timeout=240)
    out[tag]={"exit_code":p.returncode}
    (P/f"gpu_suite_status{'_'+suffix if suffix else ''}.json").write_text(json.dumps(out,indent=2))
    print(tag,p.returncode,flush=True)
    if p.returncode:break
